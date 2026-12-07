"""Chapter 1: the tokenizer both arms share.

A byte-level BPE trained on the training stories only (never on validation text). Special tokens for the later
stages (chat turns, tool calls) are reserved now: changing the vocabulary after a model is trained breaks the
model, which is the lesson minimind's README gives for not retraining its tokenizer.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIALS = [
    "<|pad|>",          # id 0: padding, never predicted
    "<|endoftext|>",    # id 1: ends a story / an answer
    "<|user|>",         # SFT: start of a user turn
    "<|assistant|>",    # SFT: start of an assistant turn
    "<|end|>",          # SFT: end of a turn
    "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",  # tool use (chapter 11)
]
PAD, EOT = 0, 1


def train_bpe(texts: Iterable[str], vocab_size: int = 8192) -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIALS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),  # all 256 bytes: nothing is ever unknown
        show_progress=False,
    )
    tok.train_from_iterator(texts, trainer=trainer)
    assert tok.token_to_id("<|pad|>") == PAD and tok.token_to_id("<|endoftext|>") == EOT
    return tok


def save(tok: Tokenizer, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(path))
    return file_sha256(path)


def load(path: Path) -> Tokenizer:
    return Tokenizer.from_file(str(path))


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
