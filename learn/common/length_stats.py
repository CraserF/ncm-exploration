"""Story-length statistics of a tokenised stream (stories are separated by the end-of-text id).

    python -m learn.common.length_stats --stream data/tokenized/val.bin

Why it matters: NCM's TinyStories setup uses fixed 128-token targets, so the share of stories longer than 128 tokens is the
share that gets truncated. Appends a `probe` run record so the numbers behind claims are traceable.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ncmlab import runs

from . import tokenizer as tk


def story_lengths(tokens: np.ndarray) -> np.ndarray:
    """Token count per story, excluding the end-of-text token."""
    ends = np.flatnonzero(tokens == tk.EOT)
    starts = np.concatenate([[0], ends[:-1] + 1])
    return ends - starts


def summarise(lengths: np.ndarray, cuts=(128, 256, 512)) -> dict:
    out = {"stories": int(len(lengths)), "mean": float(lengths.mean()), "median": float(np.median(lengths)),
           "p95": float(np.percentile(lengths, 95)), "max": int(lengths.max())}
    for c in cuts:
        out[f"share_gt_{c}"] = float((lengths > c).mean())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream", required=True)
    ap.add_argument("--claims", nargs="*", default=[])
    ap.add_argument("--no-record", action="store_true")
    a = ap.parse_args()
    tokens = np.memmap(a.stream, dtype=np.uint16, mode="r")
    stats = summarise(story_lengths(np.asarray(tokens)))
    print(stats)
    if not a.no_record:
        rec = runs.new_run(arch="shared", track="learn", stage="probe", seed=0,
                           config={"probe": "story_length_stats", "stream": a.stream}, claims=a.claims)
        runs.append(runs.finish(rec, status="completed", metrics=stats), Path("runs/runs.jsonl"))
        print("recorded", rec["run_id"])


if __name__ == "__main__":
    main()
