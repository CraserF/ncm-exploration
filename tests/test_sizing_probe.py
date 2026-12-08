from learn.ncm.sizing_probe import ar_probe, ncm_probe


def test_probe_reports_positions_and_params_on_cpu():
    ar = ar_probe(32, 1, 2, batch=2, dev="cpu", warmup=0, steps=1)
    nc = ncm_probe(32, 1, 2, batch=2, dev="cpu", warmup=0, steps=1)
    assert ar["positions_per_step"] == 2 * 128
    assert nc["positions_per_step"] == 2 * 641          # 1 prefix + levels 1..11 (640)
    assert ar["step_s"] > 0 and nc["step_s"] > 0 and nc["encode_s"] > 0
    assert nc["tokenizer_params"] > nc["params"]         # the frozen tokenizer is the bigger part at this tiny width
