"""Sizing probe (M2): what does one training step cost, per trunk size, for the NCM generator and for an AR model of the same width and depth?

    python -m learn.ncm.sizing_probe --device mps --sizes 256:4:4 384:6:6 --batches 4
    python -m learn.ncm.sizing_probe --device cuda --dtype bf16 --sizes 512:8:8 768:12:12 --batches 16 32 64   # Colab: notebooks/03_sizing_probe.ipynb

A size is dim:layers:heads. For each size and batch we time a full training step (forward, backward, AdamW) of
  - the AR model on 128-token windows (vocab 8192, tied embeddings), and
  - the NCM generator on the 641-position hierarchy of the same windows, with an UNTRAINED tokenizer at the paper's shape
    (V = 4096 per level, width 384; only its shapes matter for cost), timing the tokenizer's encode separately.
Both use the same block (full multi-head attention, SwiGLU 8/3). Tokens are random ids: step cost does not depend on content.
Each probe also records the loss of its last step (random tokens, so only finiteness means anything: a bf16 problem would show as NaN or inf).
Timing is the median of the timed steps after warm-up, with a device sync around each. Memory: CUDA reports the true peak (reset per probe);
MPS has no peak counter, so we report the driver's figure at the end of a step, which retains the high-water mark (indicative only).
An out-of-memory batch is recorded as an error row and the larger batches of that size are skipped.
--dtype bf16 uses autocast on CUDA, as the trainers do (the tokenizer's encode stays in fp32); --compile wraps both models in torch.compile and is
UNTESTED on the NCM generator (its forward reads per-level accuracies, which may break the graph). What this does NOT measure: loss, sampling cost.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import math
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
        torch.cuda.reset_peak_memory_stats()


def amp_ctx(dev: str, amp: bool):
    return torch.autocast(device_type=dev, dtype=torch.bfloat16) if amp else contextlib.nullcontext()


def time_steps(step_fn, dev: str, warmup: int, steps: int) -> tuple[float, float]:
    """Median seconds per step, and device memory (MB) after the last step."""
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


def ar_probe(dim: int, layers: int, heads: int, batch: int, dev: str, warmup: int, steps: int, amp: bool = False, compile_: bool = False) -> dict:
    c = ARConfig(dim=dim, layers=layers, heads=heads, kv_heads=heads, max_seq=128)
    m = ARModel(c).to(dev).train()
    fwd = torch.compile(m) if compile_ else m
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
    x = torch.randint(0, c.vocab_size, (batch, 128), device=dev)

    last: dict = {}

    def step() -> float:
        with amp_ctx(dev, amp):
            _, loss = fwd(x, x)
        loss.backward()
        last["loss"] = loss.item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        return mem_mb(dev)

    sec, mem = time_steps(step, dev, warmup, steps)
    out = {"params": m.num_params(), "step_s": sec, "mem_mb": mem, "positions_per_step": batch * 128, "last_loss": last["loss"]}
    del m, fwd, opt
    free(dev)
    return out


def ncm_probe(dim: int, layers: int, heads: int, batch: int, dev: str, warmup: int, steps: int, amp: bool = False, compile_: bool = False) -> dict:
    tok = VQVAE(TokConfig()).to(dev).eval().requires_grad_(False)
    gc_ = GenConfig(levels=tok.c.levels, codebook=tok.c.codebook, tok_dim=tok.c.dim, dim=dim, layers=layers, heads=heads, kv_heads=heads)
    g = NCMGenerator(gc_, [tok.quant.codebooks[k].data for k in range(1, tok.quant.K)]).to(dev).train()
    fwd = torch.compile(g) if compile_ else g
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

    last: dict = {}

    def step() -> float:
        with amp_ctx(dev, amp):
            _, o = fwd(prefix, cond, tgt)
        o["loss"].backward()
        last["loss"] = o["loss"].item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        return mem_mb(dev)

    sec, mem = time_steps(step, dev, warmup, steps)
    out = {"params": g.num_params(), "tokenizer_params": tok.num_params(), "step_s": sec, "mem_mb": mem,
           "encode_s": statistics.median(enc_s[warmup:]), "positions_per_step": batch * (gc_.target_len + gc_.prefix_len),
           "last_loss": last["loss"]}
    del g, fwd, opt, tok, prefix, cond, tgt
    free(dev)
    return out


def main() -> list[dict]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", default=["256:4:4", "384:6:6"], help="dim:layers:heads")
    ap.add_argument("--batches", type=int, nargs="+", default=[4], help="windows of 128 tokens per step; tried in order per size")
    ap.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-record", action="store_true")
    a = ap.parse_args()
    dev = pick_device(a.device)
    amp = a.dtype == "bf16"
    if amp and dev != "cuda":
        raise SystemExit("--dtype bf16 is autocast on CUDA only; use fp32 here")
    torch.manual_seed(a.seed)
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else None
    t0, rows = time.time(), []
    print(f"device {dev}{' (' + gpu + ')' if gpu else ''}, {a.dtype}{', compiled' if a.compile else ''}; step = forward + backward + AdamW; "
          f"median of {a.steps} after {a.warmup} warm-up; windows of 128 tokens")
    err = None
    try:
        for s in a.sizes:
            d, l, h = (int(v) for v in s.split(":"))
            for b in a.batches:
                try:
                    ar = ar_probe(d, l, h, b, dev, a.warmup, a.steps, amp, a.compile)
                    nc = ncm_probe(d, l, h, b, dev, a.warmup, a.steps, amp, a.compile)
                except RuntimeError as e:
                    if "out of memory" not in str(e).lower():
                        raise
                    free(dev)
                    rows.append({"size": s, "batch": b, "error": "out of memory"})
                    print(f"{s:>10} batch {b:>3}  out of memory; larger batches of this size skipped", flush=True)
                    break
                row = {"size": s, "batch": b, "ar": ar, "ncm": nc, "step_ratio": nc["step_s"] / ar["step_s"],
                       "positions_ratio": nc["positions_per_step"] / ar["positions_per_step"],
                       "ar_windows_per_s": b / ar["step_s"], "ncm_windows_per_s": b / nc["step_s"]}
                rows.append(row)
                print(f"{s:>10} batch {b:>3}  AR {ar['params']/1e6:6.2f}M {ar['step_s']*1e3:7.0f} ms {ar['mem_mb']:6.0f} MB | "
                      f"NCM gen {nc['params']/1e6:6.2f}M {nc['step_s']*1e3:7.0f} ms {nc['mem_mb']:6.0f} MB (+encode {nc['encode_s']*1e3:.0f} ms) | "
                      f"time x{row['step_ratio']:.2f} (positions x{row['positions_ratio']:.2f}) | NCM {row['ncm_windows_per_s']:.1f} windows/s"
                      f"{'' if all(math.isfinite(x['last_loss']) for x in (ar, nc)) else '  NON-FINITE LOSS'}", flush=True)
    except Exception as e:  # noqa: BLE001  a crash (for example under --compile) is a finding: record it, then fail loudly
        err = f"{type(e).__name__}: {str(e)[:500]}"
        rows.append({"error": err})
        print(f"FAILED: {err}", flush=True)
    ok = [r for r in rows if "error" not in r]
    cfg = {"device": dev, "gpu": gpu, "batches": a.batches, "warmup": a.warmup, "steps": a.steps, "sizes": a.sizes, "dtype": a.dtype,
           "compile": a.compile, "torch": torch.__version__, "cuda": torch.version.cuda,
           "block": "modern, full MHA, SwiGLU 8/3", "tokenizer": "untrained, TokConfig() defaults (shape only)"}
    rec = runs.new_run(arch="shared", track="learn", stage="bench", seed=a.seed, config=cfg, claims=[])
    final = runs.finish(rec, status="completed" if (ok and err is None) else "failed", metrics={"rows": rows}, gpu_seconds=time.time() - t0 if dev == "cuda" else None,
                        note="sizing probe: step time and memory, AR vs NCM generator")
    final["wall_seconds"] = time.time() - t0
    if not a.no_record:
        runs.append(final, Path("runs/runs.jsonl"))
    if err:
        raise SystemExit(err)
    return rows


if __name__ == "__main__":
    main()
