import torch

from learn.ar.model import ARConfig, ARModel, apply_rope, rope_table

C = ARConfig(vocab_size=100, dim=64, layers=2, heads=4, kv_heads=2, max_seq=32)


def test_shapes_and_loss_at_init_is_near_log_vocab():
    torch.manual_seed(0)
    m = ARModel(C)
    ids = torch.randint(0, 100, (3, 16))
    targets = torch.randint(0, 100, (3, 16))  # independent of the input: with tied embeddings, target == input is not uniform
    logits, loss = m(ids, targets)
    assert logits.shape == (3, 16, 100)
    assert abs(loss.item() - torch.log(torch.tensor(100.0)).item()) < 0.3  # untrained model is ~uniform


def test_causality_future_tokens_do_not_change_past_logits():
    torch.manual_seed(0)
    m = ARModel(C).eval()
    a = torch.randint(0, 100, (1, 16))
    b = a.clone()
    b[0, 10:] = torch.randint(0, 100, (6,))
    la, _ = m(a)
    lb, _ = m(b)
    assert torch.allclose(la[0, :10], lb[0, :10], atol=1e-5)
    assert not torch.allclose(la[0, 12:], lb[0, 12:], atol=1e-5)


def test_ignore_index_masks_loss():
    torch.manual_seed(0)
    m = ARModel(C)
    ids = torch.randint(0, 100, (2, 8))
    t = ids.clone()
    t[:, :4] = -100
    _, l_half = m(ids, t)
    _, l_full = m(ids, ids)
    assert l_half.item() != l_full.item()


def test_tied_embeddings_counted_once():
    m = ARModel(C)
    assert m.head.weight is m.embed.weight
    assert m.num_params() - m.num_params(include_embedding=False) == 100 * 64


def test_rope_preserves_norm_and_is_relative():
    cos, sin = rope_table(16, 32, 1e4)
    x = torch.randn(1, 1, 5, 16)
    y = apply_rope(x, cos[:5], sin[:5])
    assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-5)
    q, k = torch.randn(16), torch.randn(16)

    def score(i, j):
        qi = apply_rope(q.view(1, 1, 1, 16), cos[i:i + 1], sin[i:i + 1]).flatten()
        kj = apply_rope(k.view(1, 1, 1, 16), cos[j:j + 1], sin[j:j + 1]).flatten()
        return (qi @ kj).item()

    assert abs(score(3, 1) - score(10, 8)) < 1e-4  # depends only on the offset


def test_generate_stops_at_eot_and_is_deterministic_greedy():
    torch.manual_seed(0)
    m = ARModel(C)
    ids = torch.randint(2, 100, (2, 4))
    a = m.generate(ids, 6, eot=1, temperature=0)
    b = m.generate(ids, 6, eot=1, temperature=0)
    assert torch.equal(a, b) and a.shape[1] <= 10
