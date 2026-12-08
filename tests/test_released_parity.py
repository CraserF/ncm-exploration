"""Offline checks tied to the released-checkpoint parity work. The full check (learn/ncm/parity_released.py) needs the
downloaded checkpoint; these pin what can be tested without it."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("regex")
from learn.common.blocks import PaperBlock  # noqa: E402
from learn.ncm import released as R  # noqa: E402
from learn.ncm.vqvae import VQVAE, Phi  # noqa: E402

# parameter names of one block in the released generator and tokenizer-decoder state dicts (read from the checkpoints)
RELEASED_BLOCK_KEYS = {
    "ln_1.weight", "ln_1.bias", "attn.c_attn.weight", "attn.c_attn.bias", "attn.c_proj.weight", "attn.c_proj.bias",
    "attn.q_norm.weight", "attn.k_norm.weight", "ln_2.weight", "ln_2.bias",
    "mlp.c_fc.weight", "mlp.c_fc.bias", "mlp.c_proj.weight", "mlp.c_proj.bias",
}


def test_paper_block_has_released_parameter_names():
    c = R.generator_config()
    assert set(PaperBlock(c).state_dict()) == RELEASED_BLOCK_KEYS


def test_paper_block_runs_without_rotary_positions_and_with_mask():
    c = R.tokenizer_config()
    b = PaperBlock(c)
    x = torch.randn(2, 10, c.dim)
    assert b(x, None, None, causal=False).shape == x.shape
    y_full = b(x, None, None, causal=False)
    y_causal = b(x, None, None, causal=True)
    assert not torch.allclose(y_full, y_causal)          # the decoder is bidirectional: causal=False must differ from causal


def test_phi_blend_is_h_times_one_minus_r_plus_conv_times_r():
    phi = Phi(4, 0.25)
    h = torch.randn(1, 4, 6)
    assert torch.allclose(phi(h), 0.75 * h + 0.25 * phi.conv(h), atol=1e-6)


def test_released_configs_reproduce_the_paper_parameter_counts():
    """Closes the 4,224 gap recorded in C-OURS-005: with the paper block the counts are exact (tokenizer 36,434,816 as in the
    released repo's logs and Table 5 rounding; generator 88,605,707)."""
    tok = VQVAE(R.tokenizer_config())
    assert tok.num_params() == 36_434_816
    from learn.ncm.generator import NCMGenerator
    g = NCMGenerator(R.generator_config(), [tok.quant.codebooks[k].data for k in range(1, 12)])
    assert g.num_params() == 88_605_707


def test_bpe_loader_refuses_pickled_callables(tmp_path):
    import pickle

    class Evil:
        def __reduce__(self):
            return (print, ("owned",))

    p = tmp_path / "evil.pickle"
    p.write_bytes(pickle.dumps(Evil()))
    with pytest.raises(pickle.UnpicklingError):
        R.load_data_pickle(p)
    ok = tmp_path / "ok.pickle"
    ok.write_bytes(pickle.dumps({0: b"<|endoftext|>", 1: b"a"}))
    assert R.load_data_pickle(ok) == {0: b"<|endoftext|>", 1: b"a"}


def test_released_bpe_roundtrip(tmp_path):
    import pickle
    vocab = {0: b"<|endoftext|>", 1: b"<|pad|>", **{i + 2: bytes([i]) for i in range(256)}, 258: b"th", 259: b"the"}
    (tmp_path / "v.pickle").write_bytes(pickle.dumps(vocab))
    (tmp_path / "m.pickle").write_bytes(pickle.dumps([(b"t", b"h"), (b"th", b"e")]))
    bpe = R.ReleasedBPE(tmp_path / "v.pickle", tmp_path / "m.pickle")
    ids = bpe.encode("the thin cat")
    assert ids[0] == 259 and bpe.decode(ids) == "the thin cat"
