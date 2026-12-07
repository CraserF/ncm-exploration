"""End-to-end loop test on random tokens: loss falls, resume is exact, run records validate."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from learn.ar.train import lr_at, train
from ncmlab import runs


def make_cfg(tmp_path: Path, steps: int) -> dict:
    rng = np.random.default_rng(0)
    # learnable structure: token t is followed by (t+1) mod 50, so a tiny model can learn it fast
    seq = (np.arange(20000) % 50 + 2).astype(np.uint16)
    for name in ("train", "val"):
        seq.tofile(tmp_path / f"{name}.bin")
    return dict(stage="smoke", seed=0, out_dir=str(tmp_path / "out"), data_train=str(tmp_path / "train.bin"),
                data_val=str(tmp_path / "val.bin"), tokenizer="x", device="cpu", dtype="fp32",
                model=dict(vocab_size=64, dim=32, layers=2, heads=2, kv_heads=1, max_seq=32),
                seq_len=16, batch_size=8, accum=2, steps=steps, warmup=2, lr=3e-3, min_lr_frac=0.1, wd=0.1,
                betas=[0.9, 0.95], clip=1.0, eval_every=5, eval_windows=16, save_every=5)


def test_loss_falls_and_record_valid(tmp_path):
    cfg = make_cfg(tmp_path, 30)
    rec_path = tmp_path / "runs.jsonl"
    res = train(cfg, rec_path)
    assert res["status"] == "completed"
    assert res["metrics"]["val_ppl"] < 20  # a uniform model scores 64; 30 steps must get well below
    assert runs.lint(rec_path, set()) == []


def test_resume_is_bit_exact(tmp_path):
    a = tmp_path / "a"; b = tmp_path / "b"
    a.mkdir(); b.mkdir()
    train(make_cfg(a, 10), None)                              # uninterrupted
    leg = make_cfg(b, 10)
    first = train({**leg, "stop_after": 5}, None)            # pause at step 5 (checkpoint written)
    assert first["status"] == "paused" and first["step"] == 5
    train(leg, None)                                          # same command again: resumes from step 5
    wa = torch.load(a / "out" / "ckpt.pt", weights_only=True)["model"]
    wb = torch.load(b / "out" / "ckpt.pt", weights_only=True)["model"]
    assert all(torch.equal(wa[k], wb[k]) for k in wa)


def test_lr_schedule_shape():
    cfg = dict(lr=1.0, warmup=10, steps=100, min_lr_frac=0.1)
    assert lr_at(0, cfg) == pytest.approx(0.1)
    assert lr_at(9, cfg) == pytest.approx(1.0)
    assert lr_at(100, cfg) == pytest.approx(0.1)
    assert lr_at(55, cfg) < lr_at(20, cfg)
