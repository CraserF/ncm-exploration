from pathlib import Path

import yaml

from ncmlab import refs

ROOT = Path(__file__).resolve().parents[1]


def make_repo(tmp_path: Path, sources: list[dict], claims: list[dict], doc: str = "") -> Path:
    (tmp_path / "refs").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "refs" / "sources.yaml").write_text(yaml.safe_dump({"sources": sources}))
    (tmp_path / "refs" / "claims.yaml").write_text(yaml.safe_dump({"claims": claims}))
    (tmp_path / "docs" / "a.md").write_text(doc)
    return tmp_path


def src(**kw):
    base = dict(id="s1", kind="paper", title="T", status="ABS", coverage="abstract", verified_on="2026-12-06",
                url="https://example.org/x")
    base.update(kw)
    return base


def claim(**kw):
    base = dict(id="C-1", type="source-claim", text="x", status="source-stated", sources=["s1"])
    base.update(kw)
    return base


def test_real_repo_refs_lint_clean():
    rep = refs.lint(ROOT)
    assert rep.errors == [], rep.errors


def test_valid_minimal(tmp_path):
    root = make_repo(tmp_path, [src()], [claim()], "see [@s1] and [claim:C-1]")
    assert refs.lint(root).ok


def test_unknown_cites_fail(tmp_path):
    root = make_repo(tmp_path, [src()], [claim()], "[@nope] [claim:C-9]")
    rep = refs.lint(root)
    assert any("unknown source [@nope]" in e for e in rep.errors)
    assert any("unknown claim [claim:C-9]" in e for e in rep.errors)


def test_code_spans_are_not_citations(tmp_path):
    root = make_repo(tmp_path, [src()], [claim()], "use `[@whatever]` and\n```\n[claim:C-X]\n```\nreal [@s1]")
    assert refs.lint(root).ok


def test_arxiv_id_needs_id_check(tmp_path):
    root = make_repo(tmp_path, [src(arxiv="2305.18290")], [])
    assert any("id_check" in e for e in refs.lint(root).errors)


def test_from_memory_id_cannot_have_strong_status(tmp_path):
    s = src(arxiv="2305.18290", id_check="from-memory", status="PDF-READ", verified_by="me", sha256="x")
    assert any("from memory" in e for e in refs.lint(make_repo(tmp_path, [s], [])).errors)


def test_strong_status_needs_verified_by(tmp_path):
    s = src(status="CODE-READ")
    assert any("verified_by" in e for e in refs.lint(make_repo(tmp_path, [s], [])).errors)


def test_spot_checked_needs_strong_source(tmp_path):
    root = make_repo(tmp_path, [src(status="SUMMARISED")], [claim(status="spot-checked")])
    assert any("spot-checked needs" in e for e in refs.lint(root).errors)
    (tmp_path / "b").mkdir()
    ok = make_repo(tmp_path / "b", [src(status="PDF-READ", verified_by="me", sha256="x")],
                   [claim(status="spot-checked")])
    assert refs.lint(ok).ok


def test_our_result_rules(tmp_path):
    bad = claim(type="our-result", status="reproduced", sources=[], runs=[])
    assert any("lists no runs" in e for e in refs.lint(make_repo(tmp_path, [src()], [bad])).errors)
    (tmp_path / "c").mkdir()
    pending = claim(type="our-result", status="pending-run", sources=[], runs=[])
    assert refs.lint(make_repo(tmp_path / "c", [src()], [pending])).ok


def test_duplicate_ids(tmp_path):
    root = make_repo(tmp_path, [src(), src()], [claim(), claim()])
    errs = refs.lint(root).errors
    assert any("duplicate source" in e for e in errs) and any("duplicate claim" in e for e in errs)


def test_build_outputs(tmp_path):
    root = make_repo(tmp_path, [src(arxiv="2610.14162", id_check="confirmed", authors="Kumbong, Re & Co")], [claim()])
    refs.build(root)
    bib = (root / "refs" / "refs.bib").read_text()
    assert "eprint = {2610.14162}" in bib and r"Kumbong and Re \& Co" in bib
    llms = (root / "refs" / "llms.txt").read_text()
    assert llms.startswith("# NCM x minimind") and "C-1 [source-claim" not in llms and "C-1 [source-stated]" in llms
