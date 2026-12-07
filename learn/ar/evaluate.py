"""Chapter 5: measuring the autoregressive model.

Validation NLL/perplexity is exact for an autoregressive model: exp(mean negative log-likelihood per token). It is the
number to watch while training. Perplexity is only comparable between models that share a tokenizer and a data split.
"""
from __future__ import annotations

import math

import torch

from ..common.data import TokenStream


@torch.no_grad()
def val_loss(model, stream: TokenStream, seq_len: int, max_windows: int, device: str, batch: int = 32) -> dict:
    model.eval()
    x, y = stream.eval_windows(seq_len, max_windows)
    total, count = 0.0, 0
    for i in range(0, len(x), batch):
        xb, yb = x[i:i + batch].to(device), y[i:i + batch].to(device)
        logits, _ = model(xb)
        nll = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), yb.reshape(-1), reduction="sum")
        total += nll.item()
        count += yb.numel()
    model.train()
    mean = total / count
    return {"val_nll": mean, "val_ppl": math.exp(mean), "val_tokens": count}


@torch.no_grad()
def sample(model, tok, device: str, prompts: list[str], max_new: int = 120, temperature: float = 0.8, seed: int = 0) -> list[str]:
    from ..common import tokenizer as tk  # noqa: PLC0415

    g = torch.Generator(device=device).manual_seed(seed)
    outs = []
    for p in prompts:
        ids = torch.tensor([tok.encode(p).ids or [tk.EOT]], device=device)
        out = model.generate(ids, max_new, tk.EOT, temperature=temperature, generator=g)[0].tolist()
        outs.append(tok.decode(out))
    return outs
