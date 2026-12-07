"""Reference index: source registry, claims ledger, lint, and generated llms.txt / BibTeX.

Files (all in refs/):
  sources.yaml  every paper, repo, blog, dataset or model we rely on, with how far it was verified
  claims.yaml   every claim we make or lean on, linked to sources (and later to run ids)

Citation syntax inside docs (checked by `lint`):
  [@source-id]      cites a source in sources.yaml
  [claim:C-XXX-001] cites a claim in claims.yaml
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

# Verification scale. Maps onto the research/experiment ledger as:
#   ABS -> ABS, SNIP -> SNIP, SUMMARISED -> FULL (read through a summarising tool), UNVERIFIED -> UNVERIFIED.
# PDF-READ and CODE-READ are stronger: the assistant or user read raw text or code, not a summary.
STATUSES = ["UNVERIFIED", "SNIP", "ABS", "SUMMARISED", "PDF-READ", "CODE-READ", "REPRODUCED"]
STRONG = {"PDF-READ", "CODE-READ", "REPRODUCED"}
KINDS = {"paper", "repo", "blog", "dataset", "model", "docs"}
ID_CHECKS = {"confirmed", "from-memory"}

CLAIM_TYPES = {"source-claim", "derived", "our-result", "decision"}
CLAIM_STATUSES = {"unverified", "source-stated", "spot-checked", "reproduced", "contradicted", "pending-run"}

ARXIV_RE = re.compile(r"^\d{4}\.\d{4,5}(v\d+)?$")
CITE_RE = re.compile(r"\[@([A-Za-z0-9_.:-]+)\]")
CLAIM_CITE_RE = re.compile(r"\[claim:([A-Za-z0-9_.-]+)\]")
CODE_RE = re.compile(r"```.*?```|`[^`\n]*`", re.DOTALL)


@dataclass
class Report:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def err(self, msg: str) -> None:
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)

    @property
    def ok(self) -> bool:
        return not self.errors


def _load(path: Path, key: str) -> list[dict]:
    if not path.exists():
        return []
    data = yaml.safe_load(path.read_text()) or {}
    items = data.get(key) or []
    if not isinstance(items, list):
        raise ValueError(f"{path}: '{key}' must be a list")
    return items


def load_sources(root: Path) -> list[dict]:
    return _load(root / "refs" / "sources.yaml", "sources")


def load_claims(root: Path) -> list[dict]:
    return _load(root / "refs" / "claims.yaml", "claims")


def lint_sources(sources: list[dict], rep: Report) -> dict[str, dict]:
    by_id: dict[str, dict] = {}
    for s in sources:
        sid = s.get("id")
        if not sid:
            rep.err(f"source without id: {s.get('title')!r}")
            continue
        if sid in by_id:
            rep.err(f"duplicate source id: {sid}")
        by_id[sid] = s
        for req in ("kind", "title", "status", "coverage", "verified_on"):
            if not s.get(req):
                rep.err(f"source {sid}: missing '{req}'")
        if s.get("kind") and s["kind"] not in KINDS:
            rep.err(f"source {sid}: kind '{s['kind']}' not in {sorted(KINDS)}")
        if s.get("status") and s["status"] not in STATUSES:
            rep.err(f"source {sid}: status '{s['status']}' not in {STATUSES}")
        arxiv = s.get("arxiv")
        if arxiv:
            if not ARXIV_RE.match(str(arxiv)):
                rep.err(f"source {sid}: bad arxiv id '{arxiv}'")
            if s.get("id_check") not in ID_CHECKS:
                rep.err(f"source {sid}: arxiv id needs id_check in {sorted(ID_CHECKS)}")
            if s.get("id_check") == "from-memory" and s.get("status") in STRONG:
                rep.err(f"source {sid}: status {s['status']} but arxiv id is from memory; confirm the id first")
        if s.get("status") in STRONG and not s.get("verified_by"):
            rep.err(f"source {sid}: status {s['status']} needs 'verified_by'")
        if not (s.get("url") or s.get("arxiv")):
            rep.err(f"source {sid}: needs url or arxiv")
        if s.get("kind") == "paper" and s.get("status") == "PDF-READ" and not s.get("sha256"):
            rep.warn(f"source {sid}: PDF-READ without sha256 of the PDF read")
    return by_id


def lint_claims(claims: list[dict], sources: dict[str, dict], rep: Report) -> dict[str, dict]:
    by_id: dict[str, dict] = {}
    for c in claims:
        cid = c.get("id")
        if not cid:
            rep.err(f"claim without id: {str(c.get('text'))[:50]!r}")
            continue
        if cid in by_id:
            rep.err(f"duplicate claim id: {cid}")
        by_id[cid] = c
        for req in ("text", "type", "status"):
            if not c.get(req):
                rep.err(f"claim {cid}: missing '{req}'")
        if c.get("type") and c["type"] not in CLAIM_TYPES:
            rep.err(f"claim {cid}: type '{c['type']}' not in {sorted(CLAIM_TYPES)}")
        if c.get("status") and c["status"] not in CLAIM_STATUSES:
            rep.err(f"claim {cid}: status '{c['status']}' not in {sorted(CLAIM_STATUSES)}")
        cited = c.get("sources") or []
        for ref in cited:
            sid = ref.get("source") if isinstance(ref, dict) else ref
            if sid not in sources:
                rep.err(f"claim {cid}: unknown source '{sid}'")
        ctype, status = c.get("type"), c.get("status")
        if ctype == "source-claim" and not cited:
            rep.err(f"claim {cid}: source-claim needs at least one source")
        if ctype == "our-result":
            if status in {"reproduced", "spot-checked"} and not c.get("runs"):
                rep.err(f"claim {cid}: our-result marked {status} but lists no runs")
            if not c.get("runs") and status != "pending-run":
                rep.err(f"claim {cid}: our-result with no runs must have status pending-run")
        if status == "spot-checked":
            strong = [
                (r.get("source") if isinstance(r, dict) else r)
                for r in cited
                if sources.get(r.get("source") if isinstance(r, dict) else r, {}).get("status") in STRONG
            ]
            if not strong:
                rep.err(f"claim {cid}: spot-checked needs a cited source read at PDF-READ/CODE-READ or stronger")
    return by_id


def scan_citations(root: Path, sources: dict[str, dict], claims: dict[str, dict], rep: Report) -> set[str]:
    used: set[str] = set()
    paths = list(root.glob("docs/**/*.md")) + list(root.glob("tutorial/**/*.md")) + list(root.glob("*.md"))
    for p in paths:
        text = CODE_RE.sub("", p.read_text())  # examples in code spans/fences are not citations
        for m in CITE_RE.finditer(text):
            if m.group(1) not in sources:
                rep.err(f"{p.relative_to(root)}: cites unknown source [@{m.group(1)}]")
            used.add(m.group(1))
        for m in CLAIM_CITE_RE.finditer(text):
            if m.group(1) not in claims:
                rep.err(f"{p.relative_to(root)}: cites unknown claim [claim:{m.group(1)}]")
    return used


def lint(root: Path) -> Report:
    rep = Report()
    sources = lint_sources(load_sources(root), rep)
    claims = lint_claims(load_claims(root), sources, rep)
    used = scan_citations(root, sources, claims, rep)
    for sid in sorted(set(sources) - used):
        rep.warn(f"source {sid} is not cited in any document")
    return rep


# ---------------------------------------------------------------- generated outputs

def _bib_key(s: dict) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", s["id"])


def _bib_escape(text: str) -> str:
    return text.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")


def build_bibtex(sources: list[dict]) -> str:
    out = ["% Generated by `python -m ncmlab.cli refs build` from refs/sources.yaml. Do not edit.", ""]
    for s in sources:
        if s["kind"] not in {"paper", "repo", "blog", "dataset", "model", "docs"}:
            continue
        entry = "misc"
        fields = [("title", "{" + _bib_escape(s["title"]) + "}")]
        authors = s.get("authors")
        if authors:
            # sources.yaml keeps authors as a comma list of surnames; BibTeX wants "and"
            fields.append(("author", "{" + _bib_escape(authors.replace(", ", " and ")) + "}"))
        if s.get("year"):
            fields.append(("year", "{" + str(s["year"]) + "}"))
        if s.get("arxiv"):
            fields += [("eprint", "{" + str(s["arxiv"]) + "}"), ("archivePrefix", "{arXiv}")]
        if s.get("url"):
            fields.append(("url", "{" + s["url"] + "}"))
        note = f"verification: {s['status']}"
        if s.get("id_check") == "from-memory":
            note += "; arXiv id from memory, unchecked"
        fields.append(("note", "{" + note + "}"))
        body = ",\n".join(f"  {k} = {v}" for k, v in fields)
        out.append(f"@{entry}{{{_bib_key(s)},\n{body}\n}}\n")
    return "\n".join(out)


def build_llms_txt(root: Path, sources: list[dict], claims: list[dict]) -> str:
    """llms.txt-style index (https://llmstxt.org): H1, blockquote summary, H2 sections of links."""
    lines = [
        "# NCM x minimind",
        "",
        "> Research project: push Next-Concept Modeling (NCM) through the full minimind-style LLM pipeline "
        "(tokenizer, pretraining, SFT, LoRA, distillation, DPO, GRPO, tool use), compare with an "
        "autoregressive baseline, and keep every source, claim and run traceable. Generated file: do not edit.",
        "",
        "## Project documents",
    ]
    docs = [
        ("README.md", "What this repo is and how to run it"),
        ("docs/roadmap.md", "Milestones M0-M9 and open decisions"),
        ("docs/comparison-protocol.md", "Draft protocol for the AR vs NCM comparison (not yet locked)"),
        ("docs/decisions.md", "Decisions with date, alternatives and who decided"),
        ("docs/notes/ncm-paper.md", "What NCM is, what the repo releases, what we must build"),
        ("docs/notes/minimind.md", "minimind pipeline stages and how each maps to NCM"),
        ("tutorial/README.md", "Chapter map of the learn-by-doing tutorial"),
    ]
    for path, desc in docs:
        if (root / path).exists():
            lines.append(f"- [{path}]({path}): {desc}")
    lines += ["", "## Sources (refs/sources.yaml)"]
    for s in sources:
        link = s.get("url") or f"https://arxiv.org/abs/{s['arxiv']}"
        lines.append(f"- [{s['id']}]({link}): {s['title']} [{s['status']}]")
    lines += ["", "## Claims (refs/claims.yaml)"]
    for c in claims:
        lines.append(f"- {c['id']} [{c['status']}]: {c['text']}")
    lines += ["", "## Optional", "- [refs/refs.bib](refs/refs.bib): BibTeX for every source", ""]
    return "\n".join(lines)


def build(root: Path) -> None:
    sources, claims = load_sources(root), load_claims(root)
    (root / "refs" / "refs.bib").write_text(build_bibtex(sources))
    (root / "refs" / "llms.txt").write_text(build_llms_txt(root, sources, claims))


def status_report(root: Path) -> str:
    sources, claims = load_sources(root), load_claims(root)
    out = [f"{len(sources)} sources, {len(claims)} claims", "", "sources by verification status:"]
    for st in STATUSES:
        n = [s["id"] for s in sources if s["status"] == st]
        if n:
            out.append(f"  {st:<11} {len(n):>3}  {', '.join(n)}")
    out += ["", "claims by status:"]
    for st in sorted(CLAIM_STATUSES):
        n = [c["id"] for c in claims if c["status"] == st]
        if n:
            out.append(f"  {st:<13} {len(n):>3}")
    return "\n".join(out)
