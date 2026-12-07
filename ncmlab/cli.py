"""Command line: python -m ncmlab.cli {refs lint|refs build|refs report|runs lint|check}"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import refs, runs


def find_root(start: Path) -> Path:
    for p in [start, *start.parents]:
        if (p / "refs" / "sources.yaml").exists():
            return p
    return start


def cmd_refs_lint(root: Path) -> int:
    rep = refs.lint(root)
    for w in rep.warnings:
        print(f"warn  {w}")
    for e in rep.errors:
        print(f"ERROR {e}")
    print(f"refs lint: {len(rep.errors)} errors, {len(rep.warnings)} warnings")
    return 0 if rep.ok else 1


def cmd_runs_lint(root: Path) -> int:
    claim_ids = {c["id"] for c in refs.load_claims(root) if "id" in c}
    errs = runs.lint(root / "runs" / "runs.jsonl", claim_ids)
    for e in errs:
        print(f"ERROR {e}")
    print(f"runs lint: {len(errs)} errors")
    return 0 if not errs else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ncmlab")
    ap.add_argument("--root", type=Path, default=None, help="repo root (default: search upward for refs/sources.yaml)")
    sub = ap.add_subparsers(dest="group", required=True)
    r = sub.add_parser("refs")
    r.add_argument("action", choices=["lint", "build", "report"])
    u = sub.add_parser("runs")
    u.add_argument("action", choices=["lint"])
    sub.add_parser("check", help="refs lint + runs lint (use before every commit)")
    a = ap.parse_args(argv)
    root = a.root or find_root(Path.cwd())

    if a.group == "refs":
        if a.action == "lint":
            return cmd_refs_lint(root)
        if a.action == "build":
            refs.build(root)
            print("wrote refs/refs.bib and refs/llms.txt")
            return 0
        print(refs.status_report(root))
        return 0
    if a.group == "runs":
        return cmd_runs_lint(root)
    return max(cmd_refs_lint(root), cmd_runs_lint(root))


if __name__ == "__main__":
    sys.exit(main())
