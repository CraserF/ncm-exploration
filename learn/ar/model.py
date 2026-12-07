"""Chapter 3: a small decoder-only transformer (autoregressive arm), written to be read top to bottom.

Same ingredients as minimind-3 / Qwen3: pre-norm RMSNorm, rotary position embeddings, grouped-query attention with
per-head QK-norm, SwiGLU feed-forward, tied input/output embeddings, no biases. Written from the papers' descriptions
and the README of minimind, not copied from it. `generate` has no KV cache on purpose (chapter 12 adds it).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from learn.common.blocks import Attention, Block, RMSNorm, SwiGLU, apply_rope, rope_table  # noqa: F401 (re-exported)


@dataclass
class ARConfig:
    vocab_size: int = 8192
    dim: int = 512
    layers: int = 8
    heads: int = 8
    kv_heads: int = 4          # fewer key/value heads than query heads = grouped-query attention
    max_seq: int = 512
    rope_theta: float = 1e6
    norm_eps: float = 1e-6
    ffn_mult: float = 8 / 3    # SwiGLU uses three matrices, so 8/3 keeps cost near a 4x GELU MLP
    tie_embeddings: bool = True

    @property
    def head_dim(self) -> int:
        return self.dim // self.heads

    @property
    def ffn_dim(self) -> int:
        return int(math.ceil(self.dim * self.ffn_mult / 64) * 64)


class ARModel(nn.Module):
    def __init__(self, c: ARConfig):
        super().__init__()
        self.c = c
        self.embed = nn.Embedding(c.vocab_size, c.dim)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.norm = RMSNorm(c.dim, c.norm_eps)
        self.head = nn.Linear(c.dim, c.vocab_size, bias=False)
        if c.tie_embeddings:
            self.head.weight = self.embed.weight  # one matrix reads tokens in and writes logits out
        cos, sin = rope_table(c.head_dim, c.max_seq, c.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)
        for b in self.blocks:  # scale residual-output projections down with depth (GPT-2 trick)
            for w in (b.attn.o.weight, b.ffn.down.weight):
                nn.init.normal_(w, std=0.02 / math.sqrt(2 * c.layers))

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, ids: torch.Tensor, targets: torch.Tensor | None = None):
        x = self.embed(ids)
        for b in self.blocks:
            x = b(x, self.cos[:x.size(1)], self.sin[:x.size(1)])
        logits = self.head(self.norm(x))
        if targets is None:
            return logits, None
        # targets are already shifted by the data pipeline; -100 marks positions that do not count
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), targets.reshape(-1), ignore_index=-100)
        return logits, loss

    def num_params(self, include_embedding: bool = True) -> int:
        n = sum(p.numel() for p in self.parameters())  # tied weights are counted once by parameters()
        return n if include_embedding else n - self.embed.weight.numel()

    @torch.no_grad()
    def generate(self, ids: torch.Tensor, max_new: int, eot: int, temperature: float = 1.0, top_k: int | None = 50,
                 generator: torch.Generator | None = None) -> torch.Tensor:
        """Sample token by token. Recomputes the whole prefix each step (no KV cache): simple, O(T^2) per token."""
        self.eval()
        done = torch.zeros(ids.size(0), dtype=torch.bool, device=ids.device)
        for _ in range(max_new):
            logits, _ = self(ids[:, -self.c.max_seq:])
            logits = logits[:, -1].float() / max(temperature, 1e-6)
            if top_k:
                kth = logits.topk(top_k, dim=-1).values[:, -1, None]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            nxt = torch.multinomial(logits.softmax(-1), 1, generator=generator) if temperature > 0 else logits.argmax(-1, keepdim=True)
            nxt = torch.where(done[:, None], torch.full_like(nxt, eot), nxt)  # finished rows stay finished
            ids = torch.cat([ids, nxt], dim=1)
            done |= nxt.squeeze(1) == eot
            if done.all():
                break
        return ids
