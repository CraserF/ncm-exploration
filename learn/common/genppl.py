"""Generative perplexity (Gen-PPL) and unigram entropy: the paper's quality and diversity measures for a model with no
exact text likelihood (claims C-NCM-008, protocol in docs/comparison-protocol.md).

Follows the released scorer (evaluation/gen_ppl.py, read not run): the samples are decoded to text, re-tokenised with the reference
model's tokenizer, scored by the reference model, and the perplexity is taken over all scored tokens of the corpus (token-weighted, not
a mean of per-sample perplexities). The first token of each text is not scored (no BOS is prepended). Padding tokens are masked.

Lower Gen-PPL can be bought with lower diversity (a model that repeats one phrase scores superbly), so every number is reported with the
mean per-sample unigram entropy H, and the same two numbers for real text. Entropy here is over the GENERATOR's token ids per sample,
in nats; which tokens the paper counts is not stated, so compare entropies only with our own real-text figure.
"""
from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F


def unigram_entropy(ids) -> float:
    ids = list(ids)
    if not ids:
        return 0.0
    n = len(ids)
    return -sum(v / n * math.log(v / n) for v in Counter(ids).values())


def corpus_nll(logits: torch.Tensor, ids: torch.Tensor, mask: torch.Tensor) -> tuple[float, int]:
    """logits (B, T, V), ids (B, T), mask (B, T) bool, True for real tokens. Scores tokens 1..T-1 given their predecessors.
    Returns (sum of negative log-likelihood, number of scored tokens)."""
    logp = F.log_softmax(logits[:, :-1].float(), dim=-1)
    nll = -logp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    keep = mask[:, 1:] & mask[:, :-1]
    return float((nll * keep).sum()), int(keep.sum())


def load_reference(model_dir: Path, device: str, dtype: torch.dtype = torch.float32):
    """Reference LM. fp32 is the released scorer's setting; fp16/bf16 only to fit small machines (record the dtype in the run)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(model_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    lm = AutoModelForCausalLM.from_pretrained(model_dir, use_safetensors=True, torch_dtype=dtype).to(device).eval()
    return tok, lm


@torch.no_grad()
def gen_ppl(texts: list[str], tok, lm, device: str, batch_size: int = 16, max_length: int = 1024) -> dict:
    nll = count = 0
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=max_length).to(device)
        out = lm(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits
        if not torch.isfinite(out[enc["attention_mask"].bool()]).all():
            raise FloatingPointError("non-finite reference logits (try a wider dtype)")
        s, n = corpus_nll(out, enc["input_ids"], enc["attention_mask"].bool())
        nll, count = nll + s, count + n
    return {"gen_ppl": math.exp(nll / max(count, 1)), "scored_tokens": count, "texts": len(texts)}
