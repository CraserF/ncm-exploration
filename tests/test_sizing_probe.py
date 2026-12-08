from learn.ncm.sizing_probe import ar_probe, ncm_probe


def test_probe_reports_positions_and_params_on_cpu():
    ar = ar_probe(32, 1, 2, batch=2, dev="cpu", warmup=0, steps=1)
    nc = ncm_probe(32, 1, 2, batch=2, dev="cpu", warmup=0, steps=1)
    assert ar["positions_per_step"] == 2 * 128
    assert nc["positions_per_step"] == 2 * 641          # 1 prefix + levels 1..11 (640)
    assert ar["step_s"] > 0 and nc["step_s"] > 0 and nc["encode_s"] > 0
    assert nc["tokenizer_params"] > nc["params"]         # the frozen tokenizer is the bigger part at this tiny width


def test_cli_sweeps_batches_and_records_oom_rows(monkeypatch):
    import sys

    from learn.ncm import sizing_probe as sp

    real = sp.ncm_probe

    def fake(d, l, h, b, dev, warmup, steps, amp=False, compile_=False):
        if b >= 4:
            raise RuntimeError("CUDA out of memory. Tried to allocate 1 GiB")
        return real(d, l, h, b, dev, warmup, steps, amp, compile_)

    monkeypatch.setattr(sp, "ncm_probe", fake)
    monkeypatch.setattr(sys, "argv", ["x", "--device", "cpu", "--sizes", "32:1:2", "--batches", "1", "2", "4", "8", "--warmup", "0",
                                      "--steps", "1", "--no-record"])
    rows = sp.main()
    assert [r["batch"] for r in rows] == [1, 2, 4]                  # batch 4 failed, batch 8 skipped
    assert rows[-1] == {"size": "32:1:2", "batch": 4, "error": "out of memory"}
    assert rows[0]["ncm_windows_per_s"] > 0 and abs(rows[0]["positions_ratio"] - 641 / 128) < 1e-9


def test_bf16_refused_off_cuda(monkeypatch):
    import sys

    import pytest

    from learn.ncm import sizing_probe as sp

    monkeypatch.setattr(sys, "argv", ["x", "--device", "cpu", "--dtype", "bf16", "--no-record"])
    with pytest.raises(SystemExit):
        sp.main()


def test_crash_is_recorded_then_raised(monkeypatch, tmp_path):
    import json
    import sys

    import pytest

    from learn.ncm import sizing_probe as sp

    def boom(*a, **k):
        raise ValueError("graph break")

    monkeypatch.chdir(tmp_path)
    (tmp_path / "runs").mkdir()
    monkeypatch.setattr(sp, "ar_probe", boom)
    monkeypatch.setattr(sys, "argv", ["x", "--device", "cpu", "--sizes", "32:1:2", "--batches", "1", "--warmup", "0", "--steps", "1"])
    with pytest.raises(SystemExit):
        sp.main()
    rec = json.loads((tmp_path / "runs" / "runs.jsonl").read_text().splitlines()[-1])
    assert rec["status"] == "failed" and "graph break" in rec["metrics"]["rows"][-1]["error"]


def test_probe_records_a_finite_last_loss():
    import math

    ar = ar_probe(32, 1, 2, batch=2, dev="cpu", warmup=0, steps=1)
    nc = ncm_probe(32, 1, 2, batch=2, dev="cpu", warmup=0, steps=1)
    assert math.isfinite(ar["last_loss"]) and math.isfinite(nc["last_loss"])
