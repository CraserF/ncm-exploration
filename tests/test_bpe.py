from learn.common import bpe_from_scratch as bpe


def test_round_trip_and_merge_order():
    text = "low low low low low lower lower newest newest newest newest newest newest widest widest widest"
    merges = bpe.train(text, 10)
    assert len(merges) == 10
    ids = bpe.encode("lowest newest", merges)
    assert bpe.decode(ids, merges) == "lowest newest"
    assert len(ids) < len("lowest newest".encode())  # merges actually compress


def test_first_merge_is_most_frequent_pair():
    merges = bpe.train("aaab aaab aaab", 1)
    assert merges[0][0] == (ord("a"), ord("a"))


def test_unicode_round_trip():
    merges = bpe.train("café café naïve", 5)
    assert bpe.decode(bpe.encode("café naïve", merges), merges) == "café naïve"


def test_cleaned_unique_decontaminates_and_counts():
    from learn.common import data

    val = {data.story_hash("seen in validation")}
    stats: dict = {}
    out = list(data.cleaned_unique(iter(["a  story", "a story", "", "seen in validation", "another"]), exclude=val, stats=stats))
    assert out == ["a story", "another"]
    assert stats == {"duplicate": 1, "empty": 1, "in_validation": 1}


def test_story_lengths():
    import numpy as np

    from learn.common.length_stats import story_lengths, summarise

    toks = np.array([5, 5, 5, 1, 7, 1, 9, 9, 1], dtype=np.uint16)  # stories of length 3, 1, 2 (id 1 = end of text)
    assert story_lengths(toks).tolist() == [3, 1, 2]
    assert summarise(np.array([3, 1, 2]), cuts=(2,))["share_gt_2"] == 1 / 3
