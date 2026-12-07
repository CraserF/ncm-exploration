"""Byte-pair encoding in about 60 lines, for chapter 1. Slow and clear; learn/common/tokenizer.py uses the fast library.

BPE starts from single bytes and repeatedly merges the most frequent adjacent pair into a new token.
"""
from __future__ import annotations

import re
from collections import Counter

# Split text into "words" first so merges never cross a word boundary (GPT-2 style, simplified).
WORD_RE = re.compile(r" ?[A-Za-z]+| ?[0-9]+| ?[^A-Za-z0-9\s]+|\s+")


def words(text: str) -> list[tuple[int, ...]]:
    """Each word becomes a tuple of byte values; the leading space stays attached to the word."""
    return [tuple(w.encode("utf-8")) for w in WORD_RE.findall(text)]


def train(text: str, num_merges: int) -> list[tuple[tuple[int, int], int]]:
    """Return merges in order: ((left_id, right_id), new_id). Ids 0-255 are the raw bytes."""
    corpus = Counter(words(text))  # word -> count; merging acts on distinct words, weighted by count
    merges: list[tuple[tuple[int, int], int]] = []
    for new_id in range(256, 256 + num_merges):
        pairs: Counter[tuple[int, int]] = Counter()
        for word, n in corpus.items():
            for a, b in zip(word, word[1:]):
                pairs[(a, b)] += n
        if not pairs:
            break
        # Most frequent pair; ties broken by the smaller pair so training is deterministic.
        best = max(pairs.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))[0]
        merges.append((best, new_id))
        corpus = _apply(corpus, best, new_id)
    return merges


def _merge(word: tuple[int, ...], pair: tuple[int, int], new_id: int) -> tuple[int, ...]:
    out: list[int] = []
    i = 0
    while i < len(word):
        if i < len(word) - 1 and (word[i], word[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return tuple(out)


def _apply(corpus: Counter, pair: tuple[int, int], new_id: int) -> Counter:
    merged: Counter = Counter()
    for word, n in corpus.items():
        merged[_merge(word, pair, new_id)] += n
    return merged


def encode(text: str, merges: list[tuple[tuple[int, int], int]]) -> list[int]:
    """Apply merges in the order they were learned (that order is the whole tokenizer)."""
    out: list[int] = []
    for word in words(text):
        for pair, new_id in merges:
            word = _merge(word, pair, new_id)
        out.extend(word)
    return out


def decode(ids: list[int], merges: list[tuple[tuple[int, int], int]]) -> str:
    table: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    for (a, b), new_id in merges:
        table[new_id] = table[a] + table[b]
    return b"".join(table[i] for i in ids).decode("utf-8", errors="replace")
