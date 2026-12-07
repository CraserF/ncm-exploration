"""NCM stage 2 training: the generator learns the code hierarchy produced by the frozen tokenizer.

    python -m learn.ncm.train_generator --config configs/ncm_gen_learn_tiny.yaml

Each step: take 128-token windows, encode them with the frozen tokenizer into codes for all levels, corrupt the conditioning
codes, build the resized-reconstruction inputs from the corrupted codes, and train the generator to predict the true codes
of levels 1..K-1 in one pass with the level-weighted loss. Evaluation is teacher-forced per-level accuracy plus a few
generated samples with their diversity; text perplexity is not available for this model (docs/comparison-protocol.md).
"""
from __future__ import annotations

import argparse
import json
import math
import signal
import time
from collections import Counter
from pathlib import Path

import torch
import yaml

from ncmlab import runs

from ..ar.train import batch_for, lr_at, pick_device, save_checkpoint
from ..common import tokenizer as tk
from ..common.data import TokenStream
from .generator import GenConfig, NCMGenerator
from .vqvae import VQVAE, TokConfig


def load_tokenizer(path: Path, device: str) -> tuple[VQVAE, dict]:
    ck = torch.load(path, map_location=device, weights_only=True)
    m = ck["cfg"]["model"]
    tc = TokConfig(**{**m, "levels": tuple(m["levels"])}) if "levels" in m else TokConfig(**m)
    tok = VQVAE(tc).to(device)
    tok.load_state_dict(ck["model"])
    tok.eval().requires_grad_(False)
    return tok, ck["cfg"]


def build_generator(gc: GenConfig, tok: VQVAE, device: str) -> NCMGenerator:
    return NCMGenerator(gc, [tok.quant.codebooks[k].data for k in range(1, tok.quant.K)]).to(device)


@torch.no_grad()
def make_inputs(tok: VQVAE, g: NCMGenerator, ids: torch.Tensor, corrupt: bool):
    idx = tok.encode(ids)
    g.observe_level0(idx[0]) if g.training else None
    cond_idx = g.corrupt(idx) if corrupt else idx
    cond = tok.quant.generator_inputs(cond_idx)
    prefix = tok.wte(torch.full((ids.size(0), g.c.prefix_len), tk.EOT, dtype=torch.long, device=ids.device))
    return prefix, cond, torch.cat(idx[1:], dim=1)


@torch.no_grad()
def evaluate(g: NCMGenerator, tok: VQVAE, stream: TokenStream, bpe, seq_len: int, windows: int, device: str,
             n_samples: int = 8, batch: int = 64) -> dict:
    was = g.training
    g.eval()
    xs, _ = stream.eval_windows(seq_len, windows)
    n = xs.size(0)
    ce = torch.zeros(g.c.K - 1)
    acc = torch.zeros(g.c.K - 1)
    for s in range(0, n, batch):
        x = xs[s:s + batch].to(device)
        prefix, cond, tgt = make_inputs(tok, g, x, corrupt=False)
        _, out = g(prefix, cond, tgt)
        ce += torch.tensor(out["per_level_ce"]) * x.size(0)
        acc += torch.tensor(out["per_level_acc"]) * x.size(0)
    gen = torch.Generator(device=device).manual_seed(0)
    pre = torch.full((n_samples, g.c.prefix_len), tk.EOT, dtype=torch.long, device=device)
    toks = g.generate(tok, n_samples, pre, temperature=1.0, generator=gen)
    ents = []
    for row in toks.tolist():
        c = Counter(row)
        ents.append(-sum(v / len(row) * math.log(v / len(row)) for v in c.values()))
    g.train(was)
    return {"val_code_ce_mean": (ce / n).mean().item(), "val_code_ce_by_level": (ce / n).tolist(),
            "val_code_acc_by_level": (acc / n).tolist(), "sample_unigram_entropy": sum(ents) / len(ents),
            "samples": [bpe.decode(r) for r in toks[:4].tolist()]}


def train(cfg: dict, record_path: Path | None = Path("runs/runs.jsonl")) -> dict:
    device = pick_device(cfg.get("device", "auto"))
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg["seed"])
    tok, tok_cfg = load_tokenizer(Path(cfg["tokenizer_ckpt"]), device)
    m = cfg["model"]
    gc = GenConfig(**{**m, "levels": tok.c.levels, "codebook": tok.c.codebook, "tok_dim": tok.c.dim})
    g = build_generator(gc, tok, device)
    named = [(n, p) for n, p in g.named_parameters()]
    decay = [p for n, p in named if p.ndim >= 2 and not n.startswith("wle")]
    other = [p for n, p in named if not (p.ndim >= 2 and not n.startswith("wle"))]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg["wd"]}, {"params": other, "weight_decay": 0.0}],
                            lr=cfg["lr"], betas=tuple(cfg["betas"]), fused=(device == "cuda"))
    train_stream, val_stream = TokenStream(Path(cfg["data_train"])), TokenStream(Path(cfg["data_val"]))
    bpe = tk.load(Path(cfg["tokenizer"]))
    use_bf16 = device == "cuda" and cfg.get("dtype", "bf16") == "bf16"
    amp = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else torch.autocast(device_type="cpu", enabled=False)

    ckpt_path, step = out / "ckpt.pt", 0
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        g.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        print(f"resumed from step {step}")
    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))

    tok_sha = tk.file_sha256(Path(cfg["tokenizer_ckpt"]))
    rec = runs.new_run(arch="ncm", track="learn", stage="pretrain", seed=cfg["seed"], config=cfg, claims=cfg.get("claims", []))
    print(f"run {rec['run_id']} | device {device} | generator {g.num_params()/1e6:.2f}M | frozen tokenizer {tok.num_params()/1e6:.2f}M "
          f"| weights {g.level_weights()[:3].tolist()}...")
    log = (out / "log.jsonl").open("a")
    t0, status, last_eval, row = time.time(), "completed", {}, {}
    g.train()
    while step < cfg["steps"]:
        torch.manual_seed(cfg["seed"] * 1_000_003 + step)   # corruption draws become a function of the step: exact resume
        for gr in opt.param_groups:
            gr["lr"] = lr_at(step, cfg)
        x, _ = (t.to(device) for t in batch_for(train_stream, cfg["seed"], step, 0, cfg))
        prefix, cond, tgt = make_inputs(tok, g, x, corrupt=cfg.get("corrupt", True))
        with amp:
            _, o = g(prefix, cond, tgt)
        o["loss"].backward()
        gnorm = torch.nn.utils.clip_grad_norm_(g.parameters(), cfg["clip"]).item()
        if not math.isfinite(o["loss"].item()):
            status = "failed"
            print("non-finite loss: stopping and recording as failed")
            break
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        row = {"step": step, "loss": o["loss"].item(), "lr": opt.param_groups[0]["lr"], "gnorm": gnorm, "sec": time.time() - t0}
        if step % cfg["eval_every"] == 0 or step == cfg["steps"]:
            last_eval = evaluate(g, tok, val_stream, bpe, cfg["seq_len"], cfg["eval_windows"], device)
            row.update({k: v for k, v in last_eval.items() if k.startswith("val_code_ce_mean") or k == "sample_unigram_entropy"})
            acc = last_eval["val_code_acc_by_level"]
            print(f"step {step:>6} loss {row['loss']:.3f} val_ce {last_eval['val_code_ce_mean']:.3f} acc[first,mid,last] "
                  f"{acc[0]:.2f}/{acc[len(acc)//2]:.2f}/{acc[-1]:.2f} ent {last_eval['sample_unigram_entropy']:.2f} "
                  f"{(time.time()-t0)/60:.1f}min")
        log.write(json.dumps(row) + "\n")
        log.flush()
        if step % cfg["save_every"] == 0 or stop["flag"] or step == cfg["steps"]:
            save_checkpoint(ckpt_path, g, opt, step, cfg)
        if cfg.get("stop_after") and step >= cfg["stop_after"] and step < cfg["steps"]:
            save_checkpoint(ckpt_path, g, opt, step, cfg)
            return {"status": "paused", "step": step}
        if stop["flag"]:
            print(f"interrupted at step {step}; rerun the same command to resume")
            return {"status": "paused", "step": step}
    metrics = {**last_eval, "final_loss": row.get("loss"), "generator_params": g.num_params(), "tokenizer_params": tok.num_params(),
               "tokenizer_ckpt_sha256": tok_sha, "blocks_seen": step * cfg["batch_size"]}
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
