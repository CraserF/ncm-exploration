"""Shared transformer block for both arms: pre-norm RMSNorm, rotary positions, grouped-query attention with per-head
QK-norm, SwiGLU, no biases. The autoregressive model and the NCM generator use this same code, so any difference between
the arms comes from how they generate and not from the block (decision 2026-12-07, docs/decisions.md).

Config objects are duck-typed: anything with dim, heads, kv_heads, head_dim, ffn_dim and norm_eps works.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """x / rms(x) * weight. Cheaper than LayerNorm (no mean, no bias) and works as well in practice."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()  # normalise in fp32 even under bf16 autocast
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x) * self.weight


def rope_table(head_dim: int, max_seq: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """cos/sin for rotary embeddings: position p rotates each pair of channels by p * theta^(-2i/d)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    angles = torch.outer(torch.arange(max_seq).float(), inv_freq)  # (seq, head_dim/2)
    angles = torch.cat([angles, angles], dim=-1)                    # (seq, head_dim)
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, heads, T, head_dim). Rotate channel pairs (i, i + d/2) by the position angle."""
    half = x.shape[-1] // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos + rotated * sin


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        assert c.heads % c.kv_heads == 0 and c.dim % c.heads == 0
        self.c = c
        self.q = nn.Linear(c.dim, c.heads * c.head_dim, bias=False)
        self.k = nn.Linear(c.dim, c.kv_heads * c.head_dim, bias=False)
        self.v = nn.Linear(c.dim, c.kv_heads * c.head_dim, bias=False)
        self.o = nn.Linear(c.heads * c.head_dim, c.dim, bias=False)
        self.q_norm = RMSNorm(c.head_dim, c.norm_eps)  # QK-norm keeps attention logits bounded: stabler training
        self.k_norm = RMSNorm(c.head_dim, c.norm_eps)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mask: torch.Tensor | None = None,
                causal: bool = True) -> torch.Tensor:
        """cos/sin: rotary tables already indexed per position, shape (T, head_dim). `mask` (bool, True = may attend,
        broadcastable to (B, heads, T, T)) replaces the causal rule; the NCM generator passes its block-diagonal mask."""
        B, T, _ = x.shape
        c = self.c
        q = self.q(x).view(B, T, c.heads, c.head_dim).transpose(1, 2)
        k = self.k(x).view(B, T, c.kv_heads, c.head_dim).transpose(1, 2)
        v = self.v(x).view(B, T, c.kv_heads, c.head_dim).transpose(1, 2)
        q, k = apply_rope(self.q_norm(q), cos, sin), apply_rope(self.k_norm(k), cos, sin)
        rep = c.heads // c.kv_heads  # each key/value head serves `rep` query heads
        k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal and mask is None)  # fused attention
        return self.o(y.transpose(1, 2).reshape(B, T, c.heads * c.head_dim))


class SwiGLU(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate = nn.Linear(c.dim, c.ffn_dim, bias=False)
        self.up = nn.Linear(c.dim, c.ffn_dim, bias=False)
        self.down = nn.Linear(c.ffn_dim, c.dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.attn_norm, self.attn = RMSNorm(c.dim, c.norm_eps), Attention(c)
        self.ffn_norm, self.ffn = RMSNorm(c.dim, c.norm_eps), SwiGLU(c)

    def forward(self, x, cos, sin, mask=None, causal=True):
        x = x + self.attn(self.attn_norm(x), cos, sin, mask, causal)  # pre-norm: normalise the branch input, add to the stream
        return x + self.ffn(self.ffn_norm(x))


# ---- the released NCM block ("paper" variant) -------------------------------------------------------------------------
# Used only to load the released TinyStories checkpoint for the parity check (docs/notes/ncm-paper.md): pre-norm
# LayerNorm with bias (eps 1e-6), fused qkv projection with biases, full multi-head attention with per-head RMS QK-norm
# applied before RoPE, GELU MLP, 4x width. Parameter names match the released state dict so weights load by renaming only.
# Config: dim, heads, head_dim, ffn_dim, norm_eps. `cos`/`sin` None means no rotary positions (the released tokenizer
# decoder has none).


class PaperAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        assert c.dim % c.heads == 0
        self.c = c
        self.c_attn = nn.Linear(c.dim, 3 * c.dim, bias=True)
        self.c_proj = nn.Linear(c.dim, c.dim, bias=True)
        self.q_norm = RMSNorm(c.head_dim, c.norm_eps)
        self.k_norm = RMSNorm(c.head_dim, c.norm_eps)

    def forward(self, x, cos, sin, mask=None, causal=True):
        B, T, C = x.shape
        h, hd = self.c.heads, self.c.head_dim
        q, k, v = (t.view(B, T, h, hd).transpose(1, 2) for t in self.c_attn(x).split(C, dim=2))
        q, k = self.q_norm(q), self.k_norm(k)
        if cos is not None:
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal and mask is None)
        return self.c_proj(y.transpose(1, 2).reshape(B, T, C))


class PaperMLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c_fc = nn.Linear(c.dim, c.ffn_dim, bias=True)
        self.c_proj = nn.Linear(c.ffn_dim, c.dim, bias=True)

    def forward(self, x):
        return self.c_proj(F.gelu(self.c_fc(x)))


class PaperBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.ln_1, self.attn = nn.LayerNorm(c.dim, eps=c.norm_eps), PaperAttention(c)
        self.ln_2, self.mlp = nn.LayerNorm(c.dim, eps=c.norm_eps), PaperMLP(c)

    def forward(self, x, cos, sin, mask=None, causal=True):
        x = x + self.attn(self.ln_1(x), cos, sin, mask, causal)
        return x + self.mlp(self.ln_2(x))


def make_block(c):
    """Block factory: c.block is "modern" (default; both arms) or "paper" (parity with the released checkpoint only)."""
    return PaperBlock(c) if getattr(c, "block", "modern") == "paper" else Block(c)

