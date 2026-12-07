import json

from ncmlab import runs


CFG = {"hidden": 768, "layers": 8, "lr": 5e-4, "log_every": 100, "device": "cuda"}


def make(**kw):
    rec = runs.new_run(arch="ar", track="learn", stage="smoke", seed=0, config=CFG, claims=kw.pop("claims", []))
    return runs.finish(rec, status="completed", metrics={"loss": 1.0}, steps=10)


def test_config_hash_ignores_runtime_keys():
    a = runs.config_hash(CFG)
    b = runs.config_hash({**CFG, "log_every": 5, "device": "cpu"})
    c = runs.config_hash({**CFG, "lr": 1e-3})
    assert a == b and a != c


def test_run_id_ends_with_hash_and_validates():
    rec = make()
    assert rec["run_id"].endswith(rec["config_hash"])
    assert runs.validate(rec, set()) == []


def test_tampered_config_detected():
    rec = make()
    rec["config"] = {**rec["config"], "lr": 9.9}
    assert any("config_hash" in e for e in runs.validate(rec, set()))


def test_unknown_claim_and_bad_enums():
    rec = make(claims=["C-NOPE"])
    rec["stage"] = "magic"
    errs = runs.validate(rec, {"C-1"})
    assert any("unknown claim" in e for e in errs) and any("stage" in e for e in errs)


def test_lint_file_roundtrip_and_duplicates(tmp_path):
    p = tmp_path / "runs.jsonl"
    rec = make()
    runs.append(rec, p)
    assert runs.lint(p, set()) == []
    runs.append(rec, p)
    assert any("duplicate finished" in e for e in runs.lint(p, set()))
    p.write_text(p.read_text() + "not json\n")
    assert any("invalid JSON" in e for e in runs.lint(p, set()))


def test_missing_file_ok(tmp_path):
    assert runs.lint(tmp_path / "none.jsonl", set()) == []
    assert json.dumps(make())  # serialisable
