import math

import pytest

torch = pytest.importorskip("torch")
from learn.ncm.generator import GenConfig, NCMGenerator, block_diagonal_mask, level_positions  # noqa: E402
from learn.ncm.vqvae import VQVAE, TokConfig  # noqa: E402

LEVELS = (1, 2, 4, 8, 16)


def tok_small():
    return VQVAE(TokConfig(vocab_size=64, seq_len=16, levels=LEVELS, codebook=32, dim=16, heads=2, kv_heads=2, dropout=0.0,
                           fine_drop_prob=0.0)).eval()


def gen_small(tok, **kw):
    base = dict(levels=LEVELS, codebook=32, tok_dim=16, dim=32, layers=2, heads=4, kv_heads=2, prefix_len=1)
    base.update(kw)
    return NCMGenerator(GenConfig(**base), [tok.quant.codebooks[k].data for k in range(1, len(LEVELS))])


def make_batch(tok, B=4):
    ids = torch.randint(0, 64, (B, 16))
    idx = tok.encode(ids)
    cond = tok.quant.generator_inputs(idx)
    prefix = tok.wte(torch.zeros(B, 1, dtype=torch.long)).detach()  # frozen tokenizer: no gradient
    targets = torch.cat(idx[1:], dim=1)
    return ids, idx, prefix, cond, targets


def test_mask_and_positions():
    m = block_diagonal_mask((1, 2, 4), prefix=1)          # layout: P | L1 (2) | L2 (4)
    assert m.shape == (7, 7)
    assert m[0].tolist() == [True] + [False] * 6           # prefix sees only itself
    assert m[1].tolist() == [True, True, True, False, False, False, False]
    assert m[3].tolist() == [True, False, False, True, True, True, True]   # level 2 sees prefix + itself, not level 1
    assert level_positions((1, 2, 4), 1).tolist() == [0, 0, 1, 0, 1, 2, 3]


def test_levels_do_not_see_each_other_but_all_see_the_prefix():
    torch.manual_seed(0)
    tok = tok_small()
    g = gen_small(tok).eval()
    _, _, prefix, cond, _ = make_batch(tok)
    base, _ = g(prefix, cond)
    cond2 = cond.clone()
    cond2[:, 2:6] += 1.0                                    # level 2 (positions 2..5 of the target) changes
    other, _ = g(prefix, cond2)
    assert torch.allclose(base[0], other[0], atol=1e-5)    # level 1 untouched
    assert not torch.allclose(base[1], other[1], atol=1e-5)
    assert torch.allclose(base[2], other[2], atol=1e-5)    # level 3 untouched
    other, _ = g(prefix + 1.0, cond)
    assert all(not torch.allclose(a, b, atol=1e-5) for a, b in zip(base, other))


def test_head_logits_are_distance_softmax():
    torch.manual_seed(1)
    tok = tok_small()
    g = gen_small(tok).eval()
    h = torch.randn(3, 5, 32)
    lg = g._head(h, 1)
    z = g.proj[1](h)
    E = g.E_1
    d2 = (z[..., None, :] - E).pow(2).sum(-1)
    manual = -d2 / g.dscale_1 * g.log_inv_T[1].exp()
    # equal up to a per-position constant (|z|^2 cancels in the softmax)
    assert torch.allclose(lg.softmax(-1), manual.softmax(-1), atol=1e-5)
    assert torch.equal(lg.argmax(-1), d2.argmin(-1))       # most likely code = nearest code vector


def test_loss_weights_alpha():
    tok = tok_small()
    w0 = gen_small(tok, alpha=0.0).level_weights()
    assert torch.allclose(w0, torch.full((4,), 1 / 30))                       # 1 / (2+4+8+16)
    w1 = gen_small(tok, alpha=1.0).level_weights()
    assert torch.allclose(w1, torch.tensor([2., 4., 8., 16.]).reciprocal() / 4)


def test_alpha0_loss_is_mean_cross_entropy_over_all_positions():
    torch.manual_seed(2)
    tok = tok_small()
    g = gen_small(tok, alpha=0.0).eval()
    _, _, prefix, cond, targets = make_batch(tok)
    logits, out = g(prefix, cond, targets)
    flat = torch.cat(logits, dim=1)
    ref = torch.nn.functional.cross_entropy(flat.reshape(-1, 32), targets.reshape(-1))
    assert math.isclose(out["loss"].item(), ref.item(), rel_tol=1e-5)
    assert abs(out["loss"].item() - math.log(32)) < 0.5     # near chance at init


def test_corruption_rates_and_untouched_last_level():
    torch.manual_seed(3)
    tok = tok_small()
    g = gen_small(tok, corrupt_hi=0.8, corrupt_lo=0.2)
    idx = [torch.randint(0, 32, (4000, l)) for l in LEVELS]
    bad = g.corrupt(idx)
    changed = [(a != b).float().mean().item() for a, b in zip(idx, bad)]
    expect = [0.8, 0.6, 0.4, 0.2]                            # uniform redraw can hit the same code: rate * (1 - 1/V)
    for got, e in zip(changed[:4], expect):
        assert abs(got - e * (1 - 1 / 32)) < 0.03, (got, e)
    assert torch.equal(idx[-1], bad[-1])                     # last level is a target only
    none = gen_small(tok, corrupt_hi=0.0, corrupt_lo=0.0).corrupt(idx)
    assert all(torch.equal(a, b) for a, b in zip(idx, none))


def test_loss_falls_on_a_fixed_batch():
    torch.manual_seed(4)
    tok = tok_small()
    g = gen_small(tok)
    _, _, prefix, cond, targets = make_batch(tok, B=8)
    opt = torch.optim.AdamW(g.parameters(), lr=3e-3)
    first = g(prefix, cond, targets)[1]["loss"].item()
    for _ in range(100):
        opt.zero_grad(); g(prefix, cond, targets)[1]["loss"].backward(); opt.step()
    assert g(prefix, cond, targets)[1]["loss"].item() < 0.5 * first


def test_generation_shapes_determinism_and_unigram():
    torch.manual_seed(5)
    tok = tok_small()
    g = gen_small(tok)
    g.observe_level0(torch.zeros(500, dtype=torch.long))      # level-0 code is always 0 in "training"
    pre = torch.zeros(3, 1, dtype=torch.long)
    gen = lambda: torch.Generator().manual_seed(7)
    t1, idx = g.generate(tok, 3, pre, generator=gen(), return_codes=True)
    t2 = g.generate(tok, 3, pre, generator=gen())
    assert t1.shape == (3, 16) and torch.equal(t1, t2)
    assert [i.shape[1] for i in idx] == list(LEVELS)
    assert (idx[0] == 0).float().mean() > 0.9                 # unigram dominated by code 0
    assert g.generate(tok, 2, pre[:2], temperature=0).shape == (2, 16)


def test_generation_pass_matches_training_forward():
    """The per-level inference pass must give the same logits as the training forward on the same inputs. Found by the
    parity work: generation once let the prefix attend to the level being sampled, which training never does."""
    torch.manual_seed(2)
    tok = tok_small()
    g = gen_small(tok).eval()
    _, idx, prefix, cond, _ = make_batch(tok)
    ref, _ = g(prefix, cond)
    z_hat = torch.zeros(prefix.size(0), g.c.tok_dim, g.c.levels[-1])
    for k in range(len(LEVELS) - 1):
        z_hat = z_hat + tok.quant.contribution(tok.quant.codebooks[k].data[idx[k]], k)
        lg = g._head(g.level_hidden(g.wte(prefix), z_hat, k), k)
        assert torch.allclose(lg, ref[k], atol=1e-4), f"level {k + 1}: max diff {(lg - ref[k]).abs().max().item():.2e}"

