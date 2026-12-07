import pytest

torch = pytest.importorskip("torch")
from learn.ncm.vqvae import VQVAE, TokConfig, area_resize, cascade_strides  # noqa: E402


def small(**kw):
    base = dict(vocab_size=64, seq_len=16, levels=(1, 2, 4, 8, 16), codebook=32, dim=16, heads=2, kv_heads=2, dropout=0.0,
                fine_drop_prob=0.0, cascade_stride_base=4)
    base.update(kw)
    return TokConfig(**base)


def test_area_resize_matches_torch_area_interpolation():
    x = torch.randn(2, 5, 128)
    for size in (1, 8, 52, 76, 92, 108):   # divisible and not
        ref = torch.nn.functional.interpolate(x, size=size, mode="area")
        assert torch.allclose(area_resize(x, size), ref, atol=1e-6), size


def test_cascade_strides():
    assert cascade_strides(128, 4) == [4, 4, 4, 2]
    assert cascade_strides(16, 4) == [4, 4]


def test_forward_shapes_and_param_count():
    torch.manual_seed(0)
    m = VQVAE(small())
    ids = torch.randint(0, 64, (3, 16))
    out = m(ids)
    assert out["logits"].shape == (3, 16, 64)
    assert [i.shape for i in out["indices"]] == [(3, l) for l in (1, 2, 4, 8, 16)]
    assert torch.isfinite(out["loss"])
    assert m.num_params() == sum(p.numel() for p in m.parameters())


def test_cascade_starts_as_pool_and_repeat():
    m = VQVAE(small())
    x = torch.randn(2, 16, 16)
    pooled = m.quant.down0(x)
    assert torch.allclose(pooled, x.mean(-1, keepdim=True), atol=1e-5)          # average over all 16 positions
    assert torch.allclose(m.quant.up0(pooled), pooled.expand(-1, -1, 16), atol=1e-5)  # then repeat


def test_codes_alone_rebuild_the_forward_reconstruction():
    """In eval mode the z_hat the decoder saw must equal the sum rebuilt from indices: this is what the generator relies on."""
    torch.manual_seed(1)
    m = VQVAE(small()).eval()
    ids = torch.randint(0, 64, (2, 16))
    z = m.encode_embeddings(ids)
    z_hat, _, idx, _ = m.quant(z)
    assert torch.allclose(m.quant.zhat_from_indices(idx), z_hat, atol=1e-5)


def test_generator_inputs_shape_and_first_block():
    torch.manual_seed(2)
    m = VQVAE(small()).eval()
    idx = m.encode(torch.randint(0, 64, (2, 16)))
    x = m.quant.generator_inputs(idx)
    assert x.shape == (2, 2 + 4 + 8 + 16, 16)          # levels 1..K-1 only: level 0 is not predicted
    first = m.quant.zhat_from_indices(idx, upto=1)       # (B, L, D) after level 0 only
    pooled = torch.nn.functional.interpolate(first.transpose(1, 2), size=2, mode="area").transpose(1, 2)
    assert torch.allclose(x[:, :2], pooled, atol=1e-5)


def test_ema_moves_codebook_only_in_training():
    torch.manual_seed(3)
    m = VQVAE(small())
    ids = torch.randint(0, 64, (4, 16))
    before = m.quant.codebooks[2].data.clone()
    m.eval(); m(ids)
    assert torch.equal(before, m.quant.codebooks[2].data)
    m.train(); m(ids)
    assert not torch.equal(before, m.quant.codebooks[2].data)
    assert all(not p.requires_grad for p in m.quant.codebooks)


def test_fine_drop_truncates_decoder_input_but_not_vq_terms():
    torch.manual_seed(4)
    m = VQVAE(small(fine_drop_prob=1.0)).train()
    ids = torch.randint(0, 64, (2, 16))
    z = m.encode_embeddings(ids)
    z_hat, vq, idx, _ = m.quant(z)
    full = m.quant.zhat_from_indices(idx)
    assert not torch.allclose(z_hat, full, atol=1e-4)   # never all K levels in a dropped step
    assert torch.isfinite(vq)


def test_reconstruction_improves_on_a_fixed_batch():
    torch.manual_seed(5)
    m = VQVAE(small(dropout=0.0))
    ids = torch.randint(0, 64, (16, 16))
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=3e-3)
    first = m(ids)["ce"].item()
    for _ in range(150):
        opt.zero_grad(); m(ids)["loss"].backward(); opt.step()
    m.eval()
    last = m(ids)
    assert last["ce"].item() < 0.5 * first, (first, last["ce"].item())
