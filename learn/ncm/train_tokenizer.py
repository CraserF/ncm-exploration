"""NCM stage 1 training: fit the multiscale VQ-VAE to reconstruct fixed-length blocks of text tokens.

    python -m learn.ncm.train_tokenizer --config configs/ncm_tok_learn_tiny.yaml

Same loop shape as learn/ar/train.py (resumable, atomic checkpoints, one run record at the end). Blocks are random
128-token windows of the training stream, so a block can start mid-story and cross an end-of-text token; how the
released recipe chunks documents is not documented (FMLM+ [49] unread), so this is our choice and is logged as such.
Evaluation reports reconstruction accuracy using only the first k levels: that curve is the tokenizer's whole point.
"""
from __future__ import annotations

import argparse
import json
import math
import signal
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from ncmlab import runs

from ..ar.train import batch_for, lr_at, pick_device, save_checkpoint
from ..common.data import TokenStream
from .vqvae import VQVAE, TokConfig


def make_optimizer(model: VQVAE, cfg: dict, device: str):
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]  # codebooks are EMA-updated, not optimised
    decay = [p for n, p in named if p.ndim >= 2 and not n.startswith(("wte", "wpe"))]
    other = [p for n, p in named if not (p.ndim >= 2 and not n.startswith(("wte", "wpe")))]
    groups = [{"params": decay, "weight_decay": cfg["wd"]}, {"params": other, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=cfg["lr"], betas=tuple(cfg["betas"]), fused=(device == "cuda"))


@torch.no_grad()
def evaluate(model: VQVAE, stream: TokenStream, seq_len: int, windows: int, device: str, batch: int = 64) -> dict:
    """Deterministic validation blocks. acc_k = token accuracy when decoding from the first k levels only."""
    model.eval()
    xs, _ = stream.eval_windows(seq_len, windows)
    windows = xs.size(0)
    K = len(model.c.levels)
    ks = sorted({1, 2, K // 2, K - 1, K})
    hit = {k: 0.0 for k in ks}
    used = [set() for _ in range(K)]
    ce_sum = 0.0
    for s in range(0, windows, batch):
        x = xs[s:s + batch].to(device)
        out = model(x)
        ce_sum += out["ce"].item() * x.size(0)
        for k in ks:
            hit[k] += (model.decode_indices(out["indices"], upto=k) == x).float().mean().item() * x.size(0)
        for i, idx in enumerate(out["indices"]):
            used[i].update(idx.unique().tolist())
    model.train()
    return {"val_ce": ce_sum / windows, **{f"val_acc_L{k}": hit[k] / windows for k in ks},
            "codes_used_frac": [len(u) / model.c.codebook for u in used]}


def train(cfg: dict, record_path: Path | None = Path("runs/runs.jsonl")) -> dict:
    device = pick_device(cfg.get("device", "auto"))
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    mc = TokConfig(**{**cfg["model"], "levels": tuple(cfg["model"]["levels"])}) if "levels" in cfg["model"] else TokConfig(**cfg["model"])
    torch.manual_seed(cfg["seed"])
    model = VQVAE(mc).to(device)
    opt = make_optimizer(model, cfg, device)
    train_stream, val_stream = TokenStream(Path(cfg["data_train"])), TokenStream(Path(cfg["data_val"]))
    use_bf16 = device == "cuda" and cfg.get("dtype", "bf16") == "bf16"
    amp = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else torch.autocast(device_type="cpu", enabled=False)

    ckpt_path, step = out / "ckpt.pt", 0
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        print(f"resumed from step {step}")
    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))

    rec = runs.new_run(arch="ncm", track="learn", stage="tokenizer", seed=cfg["seed"], config=cfg, claims=cfg.get("claims", []))
    print(f"run {rec['run_id']} | device {device} | params {model.num_params()/1e6:.2f}M")
    log = (out / "log.jsonl").open("a")
    t0, status, last_eval, row = time.time(), "completed", {}, {}
    model.train()
    while step < cfg["steps"]:
        torch.manual_seed(cfg["seed"] * 1_000_003 + step)  # dropout and the fine-drop coin become a function of the step: exact resume
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        x, _ = (t.to(device) for t in batch_for(train_stream, cfg["seed"], step, 0, cfg))
        with amp:
            o = model(x)
        o["loss"].backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"]).item()
        if not math.isfinite(o["loss"].item()):
            status = "failed"
            print("non-finite loss: stopping and recording as failed")
            break
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        row = {"step": step, "loss": o["loss"].item(), "ce": o["ce"].item(), "vq": o["vq"].item(), "acc": o["acc"].item(),
               "lr": opt.param_groups[0]["lr"], "gnorm": gnorm, "sec": time.time() - t0}
        if step % cfg["eval_every"] == 0 or step == cfg["steps"]:
            last_eval = evaluate(model, val_stream, cfg["seq_len"], cfg["eval_windows"], device)
            row.update({k: v for k, v in last_eval.items() if k != "codes_used_frac"})
            print(f"step {step:>6} ce {row['ce']:.3f} val_ce {last_eval['val_ce']:.3f} " +
                  " ".join(f"{k[8:]}={v:.3f}" for k, v in last_eval.items() if k.startswith("val_acc")) +
                  f" codes {np.mean(last_eval['codes_used_frac']):.2f} {(time.time()-t0)/60:.1f}min")
        log.write(json.dumps(row) + "\n")
        log.flush()
        if step % cfg["save_every"] == 0 or stop["flag"] or step == cfg["steps"]:
            save_checkpoint(ckpt_path, model, opt, step, cfg)
        if cfg.get("stop_after") and step >= cfg["stop_after"] and step < cfg["steps"]:
            save_checkpoint(ckpt_path, model, opt, step, cfg)
            return {"status": "paused", "step": step}
        if stop["flag"]:
            print(f"interrupted at step {step}; rerun the same command to resume")
            return {"status": "paused", "step": step}
    metrics = {**last_eval, "final_loss": row.get("loss"), "params": model.num_params(),
               "blocks_seen": step * cfg["batch_size"]}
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
    ap.add_argument("--no-record", action="store_true")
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
