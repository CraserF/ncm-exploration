"""Run records: one JSON line per finished (or failed, or censored) run, appended to runs/runs.jsonl.

A record answers: what exactly was run, on what, with which code, what came out, what it cost, and
which claims it supports. Failed and censored runs are records too; never delete them.

Same idea as research/experiment `ccx/runrecord.py`: the run id contains a hash of the scientific
config, so a changed config can never be mistaken for the old run.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Keys that do not change the science; excluded from the config hash.
RUNTIME_KEYS = {"log_every", "save_every", "num_workers", "out_dir", "device", "resume", "wandb", "stop_after"}

ARCHS = {"ar", "ncm", "shared"}  # shared = data and tokenizer work used by both arms
TRACKS = {"learn", "research"}
STAGES = {
    "data", "tokenizer", "pretrain", "sft", "lora", "distill", "dpo", "grpo", "tooluse",
    "eval", "bench", "probe", "smoke",
}
STATUSES = {"completed", "failed", "censored", "paused"}
REQUIRED = [
    "run_id", "arch", "track", "stage", "seed", "config", "config_hash", "git_commit", "git_dirty",
    "env", "status", "metrics", "claims", "started_utc",
]


def config_hash(config: dict[str, Any]) -> str:
    sci = {k: v for k, v in sorted(config.items()) if k not in RUNTIME_KEYS}
    blob = json.dumps(sci, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:8]


def _git(*args: str, cwd: Path | None = None) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def git_info(cwd: Path | None = None) -> tuple[str, bool]:
    commit = _git("rev-parse", "HEAD", cwd=cwd) or "unknown"
    dirty = bool(_git("status", "--porcelain", cwd=cwd))
    return commit, dirty


def env_info() -> dict[str, Any]:
    env: dict[str, Any] = {"python": sys.version.split()[0], "platform": platform.platform()}
    try:
        import torch  # noqa: PLC0415

        env["torch"] = torch.__version__
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
            env["cuda"] = torch.version.cuda
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            env["gpu"] = "mps"
    except ImportError:
        pass
    if "COLAB_GPU" in os.environ or "google.colab" in sys.modules:
        env["colab"] = True
        env["colab_gpu_env"] = os.environ.get("COLAB_GPU", "")
    return env


def new_run(
    *,
    arch: str,
    track: str,
    stage: str,
    seed: int,
    config: dict[str, Any],
    claims: list[str] | None = None,
    cwd: Path | None = None,
) -> dict[str, Any]:
    chash = config_hash(config)
    commit, dirty = git_info(cwd)
    return {
        "run_id": f"{arch}-{track}-{stage}-s{seed}-{chash}",
        "arch": arch,
        "track": track,
        "stage": stage,
        "seed": seed,
        "config": config,
        "config_hash": chash,
        "git_commit": commit,
        "git_dirty": dirty,
        "env": env_info(),
        "status": "paused",
        "metrics": {},
        "claims": claims or [],
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def finish(
    rec: dict[str, Any],
    *,
    status: str,
    metrics: dict[str, Any],
    gpu_seconds: float | None = None,
    colab_units: float | None = None,
    steps: int | None = None,
    note: str | None = None,
) -> dict[str, Any]:
    rec = dict(rec)
    rec["status"] = status
    rec["metrics"] = metrics
    rec["ended_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    for k, v in (("gpu_seconds", gpu_seconds), ("colab_units", colab_units), ("steps", steps), ("note", note)):
        if v is not None:
            rec[k] = v
    return rec


def append(rec: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(rec, sort_keys=True, default=str) + "\n")


def validate(rec: dict[str, Any], known_claims: set[str]) -> list[str]:
    errs: list[str] = []
    rid = rec.get("run_id", "<no id>")
    for k in REQUIRED:
        if k not in rec:
            errs.append(f"{rid}: missing '{k}'")
    if errs:
        return errs
    if rec["arch"] not in ARCHS:
        errs.append(f"{rid}: arch '{rec['arch']}' not in {sorted(ARCHS)}")
    if rec["track"] not in TRACKS:
        errs.append(f"{rid}: track '{rec['track']}' not in {sorted(TRACKS)}")
    if rec["stage"] not in STAGES:
        errs.append(f"{rid}: stage '{rec['stage']}' not in {sorted(STAGES)}")
    if rec["status"] not in STATUSES:
        errs.append(f"{rid}: status '{rec['status']}' not in {sorted(STATUSES)}")
    if config_hash(rec["config"]) != rec["config_hash"]:
        errs.append(f"{rid}: config_hash does not match config")
    if not rec["run_id"].endswith(rec["config_hash"]):
        errs.append(f"{rid}: run_id must end with config_hash")
    for c in rec["claims"]:
        if c not in known_claims:
            errs.append(f"{rid}: unknown claim '{c}'")
    return errs


def lint(path: Path, known_claims: set[str]) -> list[str]:
    if not path.exists():
        return []
    errs: list[str] = []
    seen: set[str] = set()
    for i, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as e:
            errs.append(f"{path}:{i}: invalid JSON ({e})")
            continue
        errs += validate(rec, known_claims)
        # A run may appear twice only as paused then final; flag exact duplicates of finished runs.
        key = f"{rec.get('run_id')}|{rec.get('status')}"
        if rec.get("status") in {"completed", "failed", "censored"} and key in seen:
            errs.append(f"{path}:{i}: duplicate finished record for {rec.get('run_id')}")
        seen.add(key)
    return errs
