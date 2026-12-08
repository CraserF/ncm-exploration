"""Sizing probe (M2): what does one training step cost, per trunk size, for the NCM generator and for an AR model of the same width and depth?

    python -m learn.ncm.sizing_probe --device mps --sizes 256:4:4 384:6:6 --batch 8

A size is dim:layers:heads. For each size we time a full training step (forward, backward, AdamW) of
  - the AR model on 128-token windows (vocab 8192, tied embeddings), and
  - the NCM generator on the 641-position hierarchy of the same windows, with an UNTRAINED tokenizer at the paper's shape
    (V = 4096 per level, width 384; only its shapes matter for cost), timing the tokenizer's encode separately.
Both use the same block (full multi-head attention, SwiGLU 8/3). Tokens are random ids: step cost does not depend on content.
Timing is the median of the timed steps after warm-up, with a device sync around each. Memory is the device memory the process holds at the end of a step
(on MPS the driver figure, which retains the step's high-water mark; not an exact peak). What this does NOT measure: loss, sampling cost, bf16/compile speed on CUDA.
"""
from __future__ import annotations

import argparse
import gc
import statistics
import time
from pathlib import Path

import torch

from ncmlab import runs

from ..ar.model import ARConfig, ARModel
from ..ar.train import pick_device
from .generator import GenConfig, NCMGenerator
from .train_generator import make_inputs
from .vqvae import VQVAE, TokConfig


def sync(dev: str) -> None:
    if dev == "mps":
        torch.mps.synchronize()
    elif dev == "cuda":
        torch.cuda.synchronize()


def mem_mb(dev: str) -> float:
    """Device memory held by the process. MPS has no peak counter: the driver figure includes the allocator's cache, which keeps the
    high-water mark of the step until empty_cache() (called between probes), so read it at the END of a step. Allocated-after-backward is
    NOT a peak: activations are already freed by then."""
    if dev == "mps":
        return torch.mps.driver_allocated_memory() / 2**20
    if dev == "cuda":
        return torch.cuda.max_memory_allocated() / 2**20
    return float("nan")


def free(dev: str) -> None:
    gc.collect()
    if dev == "mps":
        torch.mps.empty_cache()
    elif dev == "cuda":
        torch.cuda.empty_cache()


def time_steps(step_fn, dev: str, warmup: int, steps: int) -> tuple[float, float]:
    """Median seconds per step, and allocator MB after the last step's backward."""
    for _ in range(warmup):
        step_fn()
    ts, mem = [], 0.0
    for _ in range(steps):
        sync(dev)
        t = time.perf_counter()
        mem = step_fn()
        sync(dev)
        ts.append(time.perf_counter() - t)
    return statistics.median(ts), mem


def ar_probe(dim: int, layers: int, heads: int, batch: int, dev: str, warmup: int, steps: int) -> dict:
    c = ARConfig(dim=dim, layers=layers, heads=heads, kv_heads=heads, max_seq=128)
    m = ARModel(c).to(dev).train()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
    x = torch.randint(0, c.vocab_size, (batch, 128), device=dev)

    def step() -> float:
        _, loss = m(x, x)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        return mem_mb(dev)

    sec, mem = time_steps(step, dev, warmup, steps)
    out = {"params": m.num_params(), "step_s": sec, "mem_mb": mem, "positions_per_step": batch * 128}
    del m, opt
    free(dev)
    return out


def ncm_probe(dim: int, layers: int, heads: int, batch: int, dev: str, warmup: int, steps: int) -> dict:
    tok = VQVAE(TokConfig()).to(dev).eval().requires_grad_(False)
    gc_ = GenConfig(levels=tok.c.levels, codebook=tok.c.codebook, tok_dim=tok.c.dim, dim=dim, layers=layers, heads=heads, kv_heads=heads)
    g = NCMGenerator(gc_, [tok.quant.codebooks[k].data for k in range(1, tok.quant.K)]).to(dev).train()
    opt = torch.optim.AdamW(g.parameters(), lr=1e-4)
    ids = torch.randint(0, tok.c.vocab_size, (batch, 128), device=dev)
    enc_s = []
    for _ in range(warmup + steps):
        sync(dev)
        t = time.perf_counter()
        make_inputs(tok, g, ids, corrupt=True)
        sync(dev)
        enc_s.append(time.perf_counter() - t)
    prefix, cond, tgt = make_inputs(tok, g, ids, corrupt=True)

    def step() -> float:
        _, o = g(prefix, cond, tgt)
        o["loss"].backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        return mem_mb(dev)

    sec, mem = time_steps(step, dev, warmup, steps)
    out = {"params": g.num_params(), "tokenizer_params": tok.num_params(), "step_s": sec, "mem_mb": mem,
           "encode_s": statistics.median(enc_s[warmup:]), "positions_per_step": batch * (gc_.target_len + gc_.prefix_len)}
    del g, opt, tok, prefix, cond, tgt
    free(dev)
    return out


def main() -> list[dict]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", default=["256:4:4", "384:6:6"], help="dim:layers:heads")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-record", action="store_true")
    a = ap.parse_args()
    dev = pick_device(a.device)
    torch.manual_seed(a.seed)
    t0, rows = time.time(), []
    print(f"device {dev}, batch {a.batch} windows of 128 tokens; step = forward + backward + AdamW; median of {a.steps} after {a.warmup} warm-up")
    for s in a.sizes:
        d, l, h = (int(v) for v in s.split(":"))
        ar = ar_probe(d, l, h, a.batch, dev, a.warmup, a.steps)
        nc = ncm_probe(d, l, h, a.batch, dev, a.warmup, a.steps)
        row = {"size": s, "ar": ar, "ncm": nc, "step_ratio": nc["step_s"] / ar["step_s"],
               "positions_ratio": nc["positions_per_step"] / ar["positions_per_step"]}
        rows.append(row)
        print(f"{s:>10}  AR {ar['params']/1e6:6.2f}M {ar['step_s']*1e3:7.0f} ms {ar['mem_mb']:6.0f} MB | "
              f"NCM gen {nc['params']/1e6:6.2f}M {nc['step_s']*1e3:7.0f} ms {nc['mem_mb']:6.0f} MB (+encode {nc['encode_s']*1e3:.0f} ms) | "
              f"time x{row['step_ratio']:.2f} (positions x{row['positions_ratio']:.2f})", flush=True)
    cfg = {"device": dev, "batch": a.batch, "warmup": a.warmup, "steps": a.steps, "sizes": a.sizes, "dtype": "float32", "torch": torch.__version__,
           "block": "modern, full MHA, SwiGLU 8/3", "tokenizer": "untrained, TokConfig() defaults (shape only)"}
    rec = runs.new_run(arch="shared", track="learn", stage="bench", seed=a.seed, config=cfg, claims=[])
    final = runs.finish(rec, status="completed", metrics={"rows": rows}, note="sizing probe: step time and allocator memory, AR vs NCM generator")
    final["wall_seconds"] = time.time() - t0
    if not a.no_record:
        runs.append(final, Path("runs/runs.jsonl"))
    return rows


if __name__ == "__main__":
    main()
