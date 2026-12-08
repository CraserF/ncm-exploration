"""NCM stage 1: the multiscale residual VQ-VAE that turns a block of L text tokens into a coarse-to-fine code hierarchy.

Rebuilt from the paper's description and from a reading of the released code (claims C-NCM-016, C-NCM-017); the training
loop and loss weights are not released, so those parts are our choices and are marked. The decoder block is the shared
modern block (learn/common/blocks.py), not the paper's LayerNorm/GELU block.

Picture: tokens -> embeddings z (L positions). Level 0 summarises z with one code, level 1 codes what level 0 missed at
8 positions, and so on up to the full L positions. The running sum of the (upsampled) quantised pieces is the
reconstruction z_hat; a small decoder reads z_hat and predicts the original tokens.
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from learn.common.blocks import RMSNorm, make_block, rope_table


@dataclass
class TokConfig:
    vocab_size: int = 8192
    seq_len: int = 128                     # L: tokens per block; also the last level's length
    levels: tuple[int, ...] = (1, 8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128)  # paper's TinyStories schedule (repo config)
    codebook: int = 4096                   # V_k, same at every level
    dim: int = 384
    dec_layers: int = 1
    heads: int = 6
    kv_heads: int = 6
    ffn_mult: float = 8 / 3
    rope_theta: float = 1e4
    norm_eps: float = 1e-6
    dropout: float = 0.3                   # on the embeddings only in this learn version
    ema_decay: float = 0.95
    ema_eps: float = 1e-5
    commitment: float = 0.25
    phi_ratio: float = 0.5                 # z += (1-ratio)*h + ratio*conv3(h), per level (released form)
    fine_drop_prob: float = 0.5            # chance, per forward call, of truncating the hierarchy the decoder sees
    fine_drop_loss_on: str = "full"        # "full": VQ terms on the whole hierarchy (released code); "truncated": on the kept levels
    cascade_stride_base: int = 4           # level 0 uses a learned strided conv cascade, as released
    block: str = "modern"                  # "paper" = the released LayerNorm/GELU block, no rotary positions in the decoder (parity only)

    @property
    def head_dim(self) -> int:
        return self.dim // self.heads

    @property
    def ffn_dim(self) -> int:
        return int(math.ceil(self.dim * self.ffn_mult / 64) * 64)


@functools.lru_cache(maxsize=None)
def _area_matrix(src: int, dst: int) -> torch.Tensor:
    """(dst, src) weights of adaptive average pooling: output i averages inputs floor(i*src/dst) .. ceil((i+1)*src/dst)."""
    w = torch.zeros(dst, src)
    for i in range(dst):
        a, b = (i * src) // dst, -((-(i + 1) * src) // dst)
        w[i, a:b] = 1.0 / (b - a)
    return w


def area_resize(x: torch.Tensor, size: int) -> torch.Tensor:
    """Same result as F.interpolate(x, size, mode='area') for x (B, D, T), as a matmul: works on every device (MPS cannot
    pool non-divisible sizes) and is the form the generator inputs use."""
    if x.size(-1) == size:
        return x
    return x @ _area_matrix(x.size(-1), size).to(x.device, x.dtype).t()


def cascade_strides(length: int, base: int) -> list[int]:
    """Factor `length` into strides <= base, largest first: 128 with base 4 -> [4, 4, 4, 2]."""
    out, rest = [], length
    while rest > 1:
        s = min(base, rest)
        while rest % s:
            s -= 1
        out.append(s)
        rest //= s
    return out


class Cascade(nn.Module):
    """Learned resampling between L positions and one: strided convs down, transposed convs up. Initialised to
    average-pool (down) and repeat (up), so training starts from the plain operations and may learn something better."""

    def __init__(self, dim: int, length: int, base: int, up: bool):
        super().__init__()
        strides = cascade_strides(length, base)
        self.strides = strides[::-1] if up else strides
        mods = []
        for s in self.strides:
            conv = (nn.ConvTranspose1d if up else nn.Conv1d)(dim, dim, kernel_size=s, stride=s)
            with torch.no_grad():
                conv.weight.zero_()
                for i in range(dim):
                    if up:
                        conv.weight[i, i, :] = 1.0          # (in, out, k): copy each position s times
                    else:
                        conv.weight[i, i, :] = 1.0 / s      # (out, in, k): average
                conv.bias.zero_()
            mods.append(conv)
        self.convs = nn.ModuleList(mods)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, dim, T)
        for c in self.convs:
            x = c(x)
        return x


class Phi(nn.Module):
    """Small per-level convolution blended with the identity; smooths the upsampled codes across neighbours."""

    def __init__(self, dim: int, ratio: float):
        super().__init__()
        self.ratio = ratio
        self.conv = nn.Conv1d(dim, dim, kernel_size=3, padding=1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:  # (B, dim, L)
        return (1 - self.ratio) * h + self.ratio * self.conv(h)   # as released: h*(1-r) + conv(h)*r


class MultiscaleQuantizer(nn.Module):
    """Codebooks are updated by exponential moving averages (no gradient). Tensors are (B, T, dim) outside, (B, dim, T) in."""

    def __init__(self, c: TokConfig):
        super().__init__()
        self.c = c
        K, V, D, L = len(c.levels), c.codebook, c.dim, c.seq_len
        assert c.levels[-1] == L
        self.K = K
        self.codebooks = nn.ParameterList(nn.Parameter(torch.randn(V, D), requires_grad=False) for _ in range(K))
        for i in range(K):
            self.register_buffer(f"ema_count_{i}", torch.ones(V))
            self.register_buffer(f"ema_sum_{i}", self.codebooks[i].data.clone())
        self.phi = nn.ModuleList(Phi(D, c.phi_ratio) for _ in range(K))
        self.down0 = Cascade(D, L, c.cascade_stride_base, up=False)
        self.up0 = Cascade(D, L, c.cascade_stride_base, up=True)

    # -- resampling between L positions and level length l --------------------------------------------------------
    def down(self, x: torch.Tensor, i: int) -> torch.Tensor:           # (B, D, L) -> (B, D, l_i)
        l = self.c.levels[i]
        if i == 0:
            return self.down0(x)
        return x if i == self.K - 1 else area_resize(x, l)

    def up(self, x: torch.Tensor, i: int) -> torch.Tensor:             # (B, D, l_i) -> (B, D, L)
        if i == 0:
            return self.up0(x)
        return x if i == self.K - 1 else F.interpolate(x, size=self.c.seq_len, mode="linear", align_corners=False)

    def contribution(self, code_vectors: torch.Tensor, i: int) -> torch.Tensor:
        """What level i adds to z_hat, given its (B, l_i, D) code vectors: Phi_i(Up_i(codes)), shape (B, D, L)."""
        return self.phi[i](self.up(code_vectors.transpose(1, 2), i))

    @staticmethod
    def _nearest(x: torch.Tensor, book: torch.Tensor) -> torch.Tensor:  # x (N, D) -> indices (N,)
        d = x.pow(2).sum(1, keepdim=True) + book.pow(2).sum(1)[None] - 2 * x @ book.t()
        return d.argmin(1)

    @torch.no_grad()
    def _ema_update(self, i: int, x: torch.Tensor, idx: torch.Tensor) -> None:
        c, V = self.c, self.c.codebook
        onehot = F.one_hot(idx, V).to(x.dtype)
        count, total = getattr(self, f"ema_count_{i}"), getattr(self, f"ema_sum_{i}")
        count.mul_(c.ema_decay).add_(onehot.sum(0), alpha=1 - c.ema_decay)
        total.mul_(c.ema_decay).add_(onehot.t() @ x, alpha=1 - c.ema_decay)
        n = count.sum()
        smoothed = (count + c.ema_eps) / (n + V * c.ema_eps) * n   # Laplace smoothing keeps empty codes finite
        self.codebooks[i].data.copy_(total / smoothed[:, None])

    def forward(self, z: torch.Tensor):
        """z: (B, L, D). Returns z_hat (B, L, D), the VQ loss, indices per level (list of (B, l_i)) and per-level code usage."""
        c = self.c
        B, L, D = z.shape
        z = z.float().transpose(1, 2)                              # (B, D, L)
        z_rest, z_hat = z.detach().clone(), torch.zeros_like(z)
        keep, usage, indices = [], [], []
        drop = self.training and c.fine_drop_prob > 0 and float(torch.rand(())) < c.fine_drop_prob
        vq = z.new_zeros(())
        for i in range(self.K):
            x = self.down(z_rest, i)                               # (B, D, l_i): what is still unexplained, at this level's length
            flat = x.transpose(1, 2).reshape(-1, D)
            idx = self._nearest(flat.detach(), self.codebooks[i].data)
            if self.training:
                self._ema_update(i, flat.detach(), idx)            # update first, then look up (as released)
            q = self.codebooks[i].data[idx].view(B, c.levels[i], D)
            if i == 0:  # straight-through at level 0 only: higher levels diverged in the released code's experience
                xt = x.transpose(1, 2)
                q = xt + (q - xt).detach()
            step = self.contribution(q, i)
            z_hat = z_hat + step
            z_rest = z_rest - step
            if drop:
                keep.append(z_hat)
            vq = vq + c.commitment * F.mse_loss(z_hat.detach(), z) + F.mse_loss(z_hat, z.detach())
            indices.append(idx.view(B, c.levels[i]))
            usage.append(idx.unique().numel() / c.codebook)
        vq = vq / self.K
        if drop and len(keep) >= 2:
            z_hat = keep[int(torch.randint(0, len(keep) - 1, ()))]  # cumulative sum through levels 0..k, k < K-1
        z_hat = z + (z_hat - z).detach()                           # decoder gradient flows straight to the encoder
        return z_hat.transpose(1, 2), vq, indices, usage

    @torch.no_grad()
    def zhat_from_indices(self, indices: list[torch.Tensor], upto: int | None = None) -> torch.Tensor:
        """Rebuild z_hat (B, L, D) from codes alone, using the first `upto` levels (all if None)."""
        upto = self.K if upto is None else upto
        z_hat = 0
        for i in range(upto):
            z_hat = z_hat + self.contribution(self.codebooks[i].data[indices[i]], i)
        return z_hat.transpose(1, 2)

    @torch.no_grad()
    def generator_inputs(self, indices: list[torch.Tensor]) -> torch.Tensor:
        """Training inputs for the generator: after level k is known, the cumulative reconstruction area-resized to
        l_{k+1} positions, for k = 0..K-2, concatenated: (B, sum(l_1..l_{K-1}), D). Built from discrete codes only."""
        B = indices[0].size(0)
        z_hat, outs = torch.zeros(B, self.c.dim, self.c.seq_len, device=indices[0].device), []
        for k in range(self.K - 1):
            z_hat = z_hat + self.contribution(self.codebooks[k].data[indices[k]], k)
            outs.append(area_resize(z_hat, self.c.levels[k + 1]).transpose(1, 2))
        return torch.cat(outs, dim=1)


class VQVAE(nn.Module):
    def __init__(self, c: TokConfig):
        super().__init__()
        self.c = c
        self.wte = nn.Embedding(c.vocab_size, c.dim)
        self.wpe = nn.Embedding(c.seq_len, c.dim)    # the encoder has no attention, so position enters here and nowhere else
        self.drop = nn.Dropout(c.dropout)
        self.norm_in = nn.GroupNorm(8, c.dim, affine=False)
        self.quant = MultiscaleQuantizer(c)
        self.dec_blocks = nn.ModuleList(make_block(c) for _ in range(c.dec_layers))
        self.dec_norm = nn.LayerNorm(c.dim, eps=c.norm_eps, bias=False) if c.block == "paper" else RMSNorm(c.dim, c.norm_eps)
        self.out = nn.Linear(c.dim, c.vocab_size, bias=False)
        cos, sin = rope_table(c.head_dim, c.seq_len, c.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        for m in (self.wte, self.wpe):
            nn.init.normal_(m.weight, std=0.02)

    def encode_embeddings(self, ids: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(ids.size(1), device=ids.device)
        z = self.drop(self.wte(ids) + self.wpe(pos))
        return self.norm_in(z.transpose(1, 2)).transpose(1, 2)

    def decode(self, z_hat: torch.Tensor) -> torch.Tensor:
        x = z_hat
        for b in self.dec_blocks:
            cos, sin = (None, None) if self.c.block == "paper" else (self.cos, self.sin)   # released decoder has no rotary positions
            x = b(x, cos, sin, causal=False)                # bidirectional: every position sees the whole reconstruction
        return self.out(self.dec_norm(x))

    def forward(self, ids: torch.Tensor):
        z = self.encode_embeddings(ids)
        z_hat, vq, indices, usage = self.quant(z)
        logits = self.decode(z_hat)
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), ids.reshape(-1))
        acc = (logits.argmax(-1) == ids).float().mean()
        return {"loss": ce + vq, "ce": ce, "vq": vq, "acc": acc, "usage": usage, "indices": indices, "logits": logits}

    @torch.no_grad()
    def encode(self, ids: torch.Tensor) -> list[torch.Tensor]:
        was = self.training
        self.eval()
        _, _, indices, _ = self.quant(self.encode_embeddings(ids))
        self.train(was)
        return indices

    @torch.no_grad()
    def decode_indices(self, indices: list[torch.Tensor], upto: int | None = None) -> torch.Tensor:
        return self.decode(self.quant.zhat_from_indices(indices, upto)).argmax(-1)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())  # frozen codebooks included, as the paper's count does
