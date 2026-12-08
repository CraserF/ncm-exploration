import math

import pytest

torch = pytest.importorskip("torch")
from learn.common.genppl import corpus_nll, unigram_entropy  # noqa: E402


def test_entropy_basic():
    assert unigram_entropy([]) == 0.0
    assert unigram_entropy([5, 5, 5]) == 0.0
    assert math.isclose(unigram_entropy([1, 2, 3, 4]), math.log(4))


def test_uniform_model_gives_perplexity_equal_to_vocab_size_and_masks_padding():
    V, B, T = 7, 3, 5
    logits = torch.zeros(B, T, V)
    ids = torch.randint(0, V, (B, T))
    mask = torch.tensor([[1] * 5, [1] * 3 + [0] * 2, [1] * 2 + [0] * 3], dtype=torch.bool)
    nll, n = corpus_nll(logits, ids, mask)
    assert n == 4 + 2 + 1                       # first token of each text is never scored; padding is not scored
    assert math.isclose(math.exp(nll / n), V, rel_tol=1e-5)


def test_perfect_model_scores_perplexity_one_and_corpus_level_weighting():
    V = 5
    ids = torch.tensor([[0, 1, 2, 3], [4, 4, 0, 0]])
    logits = torch.full((2, 4, V), -50.0)
    for b in range(2):
        for t in range(3):
            logits[b, t, ids[b, t + 1]] = 50.0
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.bool)
    nll, n = corpus_nll(logits, ids, mask)
    assert n == 3 + 1 and math.isclose(math.exp(nll / n), 1.0, abs_tol=1e-4)
