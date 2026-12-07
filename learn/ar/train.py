"""Chapter 4: the pretraining loop, in one file.

    python -m learn.ar.train --config configs/ar_learn_tiny.yaml

What the loop does each step: draw a batch (a pure function of seed and step, so a resumed run sees exactly the data it
would have seen), run forward/backward on `accum` micro-batches, clip the gradient, take an AdamW step at the scheduled
learning rate. Every `eval_every` steps it measures validation perplexity; every `save_every` steps it writes a checkpoint
atomically. Run it again after an interruption (Colab disconnect, Ctrl-C) and it resumes from the last checkpoint.
At the end it appends one run record to runs/runs.jsonl.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from ncmlab import runs

from ..common import tokenizer as tk
from ..common.data import TokenStream
from .evaluate import sample, val_loss
from .model import ARConfig, ARModel


def pick_device(name: str) -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def lr_at(step: int, cfg: dict) -> float:
    """Linear warmup, then cosine decay from lr to min_lr_frac * lr. A pure function of the step: nothing to checkpoint."""
    if step < cfg["warmup"]:
        return cfg["lr"] * (step + 1) / cfg["warmup"]
    t = (step - cfg["warmup"]) / max(1, cfg["steps"] - cfg["warmup"])
    return cfg["lr"] * (cfg["min_lr_frac"] + (1 - cfg["min_lr_frac"]) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0))))


def make_optimizer(model: torch.nn.Module, cfg: dict, device: str):
    # Weight decay on matrices only: norms, and the (tied) embedding gain nothing from being shrunk toward zero.
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2 and "embed" not in n]
    other = [p for n, p in model.named_parameters() if p.ndim < 2 or "embed" in n]
    groups = [{"params": decay, "weight_decay": cfg["wd"]}, {"params": other, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=cfg["lr"], betas=tuple(cfg["betas"]), fused=(device == "cuda"))


def save_checkpoint(path: Path, model, opt, step: int, cfg: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "cfg": cfg}, tmp)
    os.replace(tmp, path)  # atomic: a crash mid-write never leaves a half checkpoint


def batch_for(stream: TokenStream, seed: int, step: int, micro: int, cfg: dict):
    rng = np.random.default_rng([seed, step, micro])  # pure function of (seed, step, micro-batch)
    return stream.batch(rng, cfg["batch_size"], cfg["seq_len"])


def train(cfg: dict, record_path: Path | None = Path("runs/runs.jsonl")) -> dict:
    device = pick_device(cfg.get("device", "auto"))
    torch.manual_seed(cfg["seed"])
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    mc = ARConfig(**cfg["model"])
    model = ARModel(mc).to(device)
    opt = make_optimizer(model, cfg, device)
    train_stream, val_stream = TokenStream(Path(cfg["data_train"])), TokenStream(Path(cfg["data_val"]))
    use_bf16 = device == "cuda" and cfg.get("dtype", "bf16") == "bf16"
    amp = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else torch.autocast(device_type="cpu", enabled=False)

    ckpt_path, step = out / "ckpt.pt", 0
    if ckpt_path.exists():  # resume
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        print(f"resumed from step {step}")

    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))  # finish the step, checkpoint, exit cleanly

    rec = runs.new_run(arch="ar", track="learn", stage=cfg.get("stage", "pretrain"), seed=cfg["seed"], config=cfg,
                       claims=cfg.get("claims", []))
    print(f"run {rec['run_id']} | device {device} | params {model.num_params()/1e6:.2f}M "
          f"({model.num_params(False)/1e6:.2f}M non-embedding)")
    log = (out / "log.jsonl").open("a")
    t0, tokens_per_step = time.time(), cfg["batch_size"] * cfg["seq_len"] * cfg["accum"]
    last_eval, status = {}, "completed"
    model.train()
    while step < cfg["steps"]:
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        loss_sum = 0.0
        for micro in range(cfg["accum"]):
            x, y = (t.to(device) for t in batch_for(train_stream, cfg["seed"], step, micro, cfg))
            with amp:
                _, loss = model(x, y)
            (loss / cfg["accum"]).backward()
            loss_sum += loss.item() / cfg["accum"]
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"]).item()
        if not math.isfinite(loss_sum):
            status = "failed"
            print("non-finite loss: stopping and recording as failed")
            break
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        row = {"step": step, "loss": loss_sum, "lr": opt.param_groups[0]["lr"], "gnorm": gnorm,
               "tokens": step * tokens_per_step, "sec": time.time() - t0}
        if step % cfg["eval_every"] == 0 or step == cfg["steps"]:
            last_eval = val_loss(model, val_stream, cfg["seq_len"], cfg["eval_windows"], device)
            row.update(last_eval)
            print(f"step {step:>6} loss {loss_sum:.3f} val_ppl {last_eval['val_ppl']:.2f} lr {row['lr']:.2e} "
                  f"{(time.time()-t0)/60:.1f}min")
        log.write(json.dumps(row) + "\n")
        log.flush()
        if step % cfg["save_every"] == 0 or stop["flag"] or step == cfg["steps"]:
            save_checkpoint(ckpt_path, model, opt, step, cfg)
        if cfg.get("stop_after") and step >= cfg["stop_after"] and step < cfg["steps"]:
            save_checkpoint(ckpt_path, model, opt, step, cfg)  # scripted pause (tests, time-boxed Colab sessions)
            return {"status": "paused", "step": step}
        if stop["flag"]:
            print(f"interrupted at step {step}; rerun the same command to resume")
            return {"status": "paused", "step": step}

    metrics = {**last_eval, "final_loss": loss_sum, "params": model.num_params(),
               "params_non_embedding": model.num_params(False), "tokens_seen": step * tokens_per_step}
    if cfg.get("sample_prompts") is not None and status == "completed":
        tok = tk.load(Path(cfg["tokenizer"]))
        metrics["samples"] = sample(model, tok, device, cfg["sample_prompts"])
    final = runs.finish(rec, status=status, metrics=metrics, steps=step, gpu_seconds=time.time() - t0 if device == "cuda" else None)
    final["wall_seconds"] = time.time() - t0
    if record_path is not None:
        runs.append(final, record_path)
    return final


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--out")
    ap.add_argument("--no-record", action="store_true", help="do not append to runs/runs.jsonl (smoke tests)")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.steps:
        cfg["steps"] = a.steps
    if a.out:
        cfg["out_dir"] = a.out
    res = train(cfg, None if a.no_record else Path("runs/runs.jsonl"))
    print(json.dumps({k: res[k] for k in ("status", "steps") if k in res}))


if __name__ == "__main__":
    main()
