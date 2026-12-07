"""Chapters 1-2 as one command: download -> train tokenizer on train stories -> tokenise train and validation.

    python -m learn.common.prepare --train-shards 1 --max-train-stories 200000 --vocab 8192

Outputs (all under $NCM_DATA, default ./data): tokenized/train.bin, tokenized/val.bin. The tokenizer (small) goes to
tokenizers/ and a manifest with sha256 of every artefact goes to manifests/ (both in git).
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

from ncmlab import runs

from . import data, tokenizer as tk


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-shards", type=int, default=1, help="how many of the 4 train parquet shards to use")
    ap.add_argument("--max-train-stories", type=int, default=None)
    ap.add_argument("--tok-stories", type=int, default=100_000, help="stories used to train the BPE")
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--name", default="tinystories")
    ap.add_argument("--claims", nargs="*", default=[])
    ap.add_argument("--no-record", action="store_true")
    a = ap.parse_args()

    t0 = time.time()
    train_paths = data.download("train", a.train_shards)
    val_paths = data.download("validation")
    print(f"downloaded {len(train_paths)} train shard(s) + validation in {time.time() - t0:.0f}s")

    # Validation hashes first: any train story that also appears in validation is dropped (TinyStories has exact
    # duplicates across its own splits; we measured 700 of the first 200,000 train stories on 2026-12-07).
    val_hashes = {data.story_hash(t) for t in data.cleaned_unique(data.read_texts(val_paths))}

    # The tokenizer sees training stories only: validation text must not influence anything we train.
    tok_texts = itertools.islice(data.cleaned_unique(data.read_texts(train_paths), exclude=val_hashes), a.tok_stories)
    tok = tk.train_bpe(tok_texts, a.vocab)
    tok_path = Path("tokenizers") / f"{a.name}-bpe{a.vocab}.json"
    tok_sha = tk.save(tok, tok_path)
    print(f"tokenizer: vocab {tok.get_vocab_size()}, sha256 {tok_sha[:12]}")

    out = data.data_dir() / "tokenized"
    info = {"tokenizer": {"file": str(tok_path), "sha256": tok_sha, "vocab": tok.get_vocab_size(),
                          "trained_on_stories": a.tok_stories, "specials": tk.SPECIALS}}
    drop: dict = {}
    train = data.build_stream(data.cleaned_unique(data.read_texts(train_paths), a.max_train_stories, exclude=val_hashes, stats=drop),
                              tok, out / "train.bin")
    train["dropped_while_reading"] = drop
    val = data.build_stream(data.cleaned_unique(data.read_texts(val_paths)), tok, out / "val.bin")
    info.update(train=train, val=val, train_shards=a.train_shards, seconds=round(time.time() - t0))
    data.write_manifest(f"{a.name}-vocab{a.vocab}", info)
    print(json.dumps({k: info[k] for k in ("train", "val")}, indent=1))
    if not a.no_record:
        cfg = {"dataset": data.REPO, "revision": data.REVISION, "train_shards": a.train_shards,
               "max_train_stories": a.max_train_stories, "tok_stories": a.tok_stories, "vocab": a.vocab}
        rec = runs.new_run(arch="shared", track="learn", stage="data", seed=0, config=cfg, claims=a.claims)
        metrics = {"tokenizer_sha256": tok_sha, "train_tokens": train["tokens"], "train_stories": train["stories"],
                   "val_tokens": val["tokens"], "val_stories": val["stories"], "train_sha256": train["sha256"],
                   "val_sha256": val["sha256"], "dropped_while_reading_train": drop}
        runs.append(runs.finish(rec, status="completed", metrics=metrics, gpu_seconds=None), Path("runs/runs.jsonl"))
        print("recorded", rec["run_id"])


if __name__ == "__main__":
    main()
