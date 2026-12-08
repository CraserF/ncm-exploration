"""NCM stage 2: the generator. Given the frozen tokenizer's code hierarchy, it learns to produce the codes of level k+1 from
the reconstruction implied by levels 0..k, for all levels in one training pass, and samples them level by level at inference.

Rebuilt from the paper and from a reading of the released code (claims C-NCM-011, C-NCM-012, C-NCM-018). Our choices, because
the training code is not released: the loss and corruption below, the prefix used in training (a single end-of-text token),
and the absence of dropout. The transformer block is the shared modern block (learn/common/blocks.py).

Layout of one training sequence: [prefix (P positions) | level 1 (l_1) | level 2 (l_2) | ... | level K-1]. Each position
holds the area-resized cumulative reconstruction at that level's length. A level attends to the prefix and to itself, never
to other levels (block-diagonal mask), and rotary positions restart at 0 in every block.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from learn.common.blocks import RMSNorm, make_block, rope_table

from .vqvae import VQVAE, area_resize


@dataclass
class GenConfig:
    levels: tuple[int, ...] = (1, 8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128)
    codebook: int = 4096
    tok_dim: int = 384                # width of the tokenizer's latent (input and head space)
    dim: int = 768
    layers: int = 12
    heads: int = 12
    kv_heads: int = 12
    prefix_len: int = 1
    ffn_mult: float = 8 / 3
    rope_theta: float = 1e5
    norm_eps: float = 1e-6
    alpha: float = 0.0                # level weighting w_k ~ l_k^-alpha; 0 = plain ELBO weighting (paper: not critical, C-NCM-011)
    corrupt_hi: float = 0.75          # corruption rate on the first conditioning level, falling linearly to corrupt_lo on the last;
    corrupt_lo: float = 0.25          # mean 0.5 as the paper states; the exact schedule is unknown (our choice)
    block: str = "modern"             # "paper" = released block (LayerNorm, GELU, biases, 4x); only for the parity check

    @property
    def head_dim(self) -> int:
        return self.dim // self.heads

    @property
    def ffn_dim(self) -> int:
        return int(math.ceil(self.dim * self.ffn_mult / 64) * 64)

    @property
    def K(self) -> int:
        return len(self.levels)

    @property
    def target_len(self) -> int:       # positions the generator predicts: levels 1..K-1
        return sum(self.levels[1:])


def block_diagonal_mask(levels: tuple[int, ...], prefix: int) -> torch.Tensor:
    """(P+T, P+T) bool, True = may attend. Prefix sees the prefix; each level sees the prefix and its own level."""
    sizes = list(levels[1:])
    ids = torch.cat([torch.full((prefix,), -1)] + [torch.full((s,), j) for j, s in enumerate(sizes)])
    same = ids[:, None] == ids[None, :]
    sees_prefix = (ids[None, :] == -1) & (ids[:, None] >= 0)
    return same | sees_prefix


def level_positions(levels: tuple[int, ...], prefix: int) -> torch.Tensor:
    """Rotary positions: 0..P-1 for the prefix, then 0..l_k-1 restarting inside every level block."""
    return torch.cat([torch.arange(prefix)] + [torch.arange(s) for s in levels[1:]])


class NCMGenerator(nn.Module):
    def __init__(self, c: GenConfig, codebooks: list[torch.Tensor]):
        """codebooks: the frozen tokenizer codebooks of levels 1..K-1, each (V, tok_dim). The output heads are tied to them."""
        super().__init__()
        self.c = c
        n = c.K - 1
        assert len(codebooks) == n
        paper = c.block == "paper"
        self.wte = nn.Linear(c.tok_dim, c.dim, bias=paper)        # latent vectors (and the prefix) -> model width
        self.wle = nn.Embedding(n, c.dim)                          # which level a position belongs to
        self.blocks = nn.ModuleList(make_block(c) for _ in range(c.layers))
        self.norm = nn.LayerNorm(c.dim, eps=c.norm_eps) if paper else RMSNorm(c.dim, c.norm_eps)
        self.proj = nn.ModuleList(nn.Linear(c.dim, c.tok_dim, bias=False) for _ in range(n))  # one head per level
        self.log_inv_T = nn.Parameter(torch.zeros(n))              # learned sharpness of each level's distance-softmax
        for j, E in enumerate(codebooks):
            self.register_buffer(f"E_{j}", E.detach().clone(), persistent=False)
            self.register_buffer(f"Esq_{j}", E.detach().pow(2).sum(-1), persistent=False)
            self.register_buffer(f"dscale_{j}", E.detach().pow(2).sum(-1).mean().clamp(min=1e-12), persistent=False)
        self.register_buffer("level0_counts", torch.ones(c.codebook))  # unigram of the single level-0 code, accumulated in training
        cos, sin = rope_table(c.head_dim, max(max(c.levels), c.prefix_len), c.rope_theta)
        pos = level_positions(c.levels, c.prefix_len)
        self.register_buffer("cos_tab", cos, persistent=False)   # per-position table, indexed by `pos` at generation time
        self.register_buffer("sin_tab", sin, persistent=False)
        self.register_buffer("cos", cos[pos], persistent=False)
        self.register_buffer("sin", sin[pos], persistent=False)
        self.register_buffer("mask", block_diagonal_mask(c.levels, c.prefix_len)[None, None], persistent=False)
        self.register_buffer("level_ids", torch.cat([torch.full((s,), j) for j, s in enumerate(c.levels[1:])]), persistent=False)
        self.apply(self._init)
        for b in self.blocks:
            for w in ((b.attn.c_proj.weight, b.mlp.c_proj.weight) if paper else (b.attn.o.weight, b.ffn.down.weight)):
                nn.init.normal_(w, std=0.02 / math.sqrt(2 * c.layers))

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    # ---- trunk and heads -----------------------------------------------------------------------------------------
    def _trunk(self, x: torch.Tensor, cos, sin, mask) -> torch.Tensor:
        for b in self.blocks:
            x = b(x, cos, sin, mask, causal=False)
        return self.norm(x)

    def _head(self, h: torch.Tensor, j: int) -> torch.Tensor:
        """Logits over level j+1's codebook: exp(s) * (2 z.E - |E|^2) / mean|E|^2, i.e. a softmax over negative squared
        distance from z = proj(h) to each frozen code vector (|z|^2 cancels). Predicting a code = pointing at a code vector."""
        z = self.proj[j](h)
        E = getattr(self, f"E_{j}")
        return (2 * z @ E.t().to(z.dtype) - getattr(self, f"Esq_{j}").to(z.dtype)) / getattr(self, f"dscale_{j}") * self.log_inv_T[j].exp()

    def forward(self, prefix: torch.Tensor, cond: torch.Tensor, targets: torch.Tensor | None = None):
        """prefix (B, P, tok_dim): the tokenizer's raw token embeddings; cond (B, T, tok_dim): resized reconstructions;
        targets (B, T): code ids of levels 1..K-1 (True codes, even when `cond` was built from corrupted ones)."""
        c, P = self.c, self.c.prefix_len
        x = self.wte(torch.cat([prefix, cond], dim=1))
        x = torch.cat([x[:, :P], x[:, P:] + self.wle(self.level_ids)], dim=1)
        h = self._trunk(x, self.cos, self.sin, self.mask)[:, P:]
        logits, start = [], 0
        for j, l in enumerate(c.levels[1:]):
            logits.append(self._head(h[:, start:start + l], j))
            start += l
        if targets is None:
            return logits, None
        return logits, self.loss(logits, targets)

    def level_weights(self) -> torch.Tensor:
        l = torch.tensor(self.c.levels[1:], dtype=torch.float)
        return l.pow(-self.c.alpha) / l.pow(1 - self.c.alpha).sum()

    def loss(self, logits: list[torch.Tensor], targets: torch.Tensor) -> dict:
        """sum_k w_k * (cross-entropy summed over level k's positions), w_k = l_k^-alpha / sum_j l_j^(1-alpha).
        alpha = 0 gives the mean over all positions: the ELBO weighting."""
        w, start, total = self.level_weights().to(targets.device), 0, 0.0
        per_level, acc = [], []
        for j, lg in enumerate(logits):
            l = lg.size(1)
            t = targets[:, start:start + l]
            ce = F.cross_entropy(lg.reshape(-1, lg.size(-1)).float(), t.reshape(-1), reduction="none").view(t.shape)
            total = total + w[j] * ce.sum(1).mean()
            per_level.append(ce.mean().item())
            acc.append((lg.argmax(-1) == t).float().mean().item())
            start += l
        return {"loss": total, "per_level_ce": per_level, "per_level_acc": acc}

    # ---- training-time corruption ------------------------------------------------------------------------------
    def corrupt(self, indices: list[torch.Tensor], generator: torch.Generator | None = None) -> list[torch.Tensor]:
        """Replace codes with uniform draws from the same codebook, at a rate falling linearly from corrupt_hi (first level)
        to corrupt_lo (last conditioning level). At inference the conditioning codes are sampled, hence imperfect; training
        on corrupted ones teaches the generator not to trust its input blindly. The last level is never an input."""
        c, n = self.c, self.c.K - 1
        rates = torch.linspace(c.corrupt_hi, c.corrupt_lo, n).tolist() if n > 1 else [c.corrupt_hi]
        out = []
        for j, idx in enumerate(indices[:n]):
            hit = torch.rand(idx.shape, device=idx.device, generator=generator) < rates[j]
            rnd = torch.randint(0, c.codebook, idx.shape, device=idx.device, generator=generator)
            out.append(torch.where(hit, rnd, idx))
        return out + [indices[-1]]

    # ---- level-0 unigram -----------------------------------------------------------------------------------------
    def observe_level0(self, idx0: torch.Tensor) -> None:
        self.level0_counts.index_add_(0, idx0.reshape(-1), torch.ones(idx0.numel(), device=idx0.device))

    def level_hidden(self, prefix: torch.Tensor, z_hat: torch.Tensor, k: int) -> torch.Tensor:
        """Hidden states (n, l_{k+1}, dim) for level k+1, given the prefix embeddings (n, P, dim) and the cumulative
        reconstruction z_hat (n, tok_dim, L). One inference pass; uses the same mask as training, restricted to this level:
        the prefix sees only itself, the level sees the prefix and itself."""
        c, P = self.c, self.c.prefix_len
        l = c.levels[k + 1]
        inp = area_resize(z_hat, l).transpose(1, 2)                                    # (n, l, D)
        x = torch.cat([prefix, self.wte(inp) + self.wle.weight[k]], dim=1)
        pos = torch.cat([torch.arange(P), torch.arange(l)]).to(x.device)
        mask = torch.ones(P + l, P + l, dtype=torch.bool, device=x.device)
        mask[:P, P:] = False                                                           # prefix must not see the level
        return self._trunk(x, self.cos_tab[pos], self.sin_tab[pos], mask[None, None])[:, P:]

    # ---- generation ----------------------------------------------------------------------------------------------
    @torch.no_grad()
    def generate(self, tok: VQVAE, n: int, prefix_ids: torch.Tensor, temperature: float = 1.0, top_k: int | None = None,
                 generator: torch.Generator | None = None, return_codes: bool = False):
        """K-1 passes plus a unigram draw. Pass k reads the reconstruction so far, resized to l_{k+1}, and samples every
        position of level k+1 independently and in parallel. prefix_ids (n, P) are token ids (e.g. end-of-text)."""
        self.eval()
        c, q = self.c, tok.quant
        dev = prefix_ids.device
        P = c.prefix_len
        prefix = self.wte(tok.wte(prefix_ids))
        probs0 = (self.level0_counts / self.level0_counts.sum())
        idx = [torch.multinomial(probs0.expand(n, -1), 1, generator=generator)]          # (n, 1): level 0 is not modelled
        z_hat = torch.zeros(n, c.tok_dim, c.levels[-1], device=dev)
        for k in range(c.K - 1):
            z_hat = z_hat + q.contribution(q.codebooks[k].data[idx[k]], k)
            l = c.levels[k + 1]
            h = self.level_hidden(prefix, z_hat, k)
            lg = self._head(h, k).float() / max(temperature, 1e-6)
            if top_k:
                lg = lg.masked_fill(lg < lg.topk(top_k, -1).values[..., -1:], float("-inf"))
            nxt = torch.multinomial(lg.softmax(-1).reshape(-1, lg.size(-1)), 1, generator=generator).view(n, l) if temperature > 0 \
                else lg.argmax(-1)
            idx.append(nxt)
        tokens = tok.decode_indices(idx)
        return (tokens, idx) if return_codes else tokens

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
