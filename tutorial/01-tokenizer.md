# Chapter 1: the tokenizer

A language model never sees text. It sees integers, and the tokenizer is the dictionary that turns one into the other, which
makes it the first decision in the pipeline and the hardest to undo: every weight the model learns is indexed by these ids, so
changing the vocabulary after training throws the model away. That is why minimind's README advises against retraining its
tokenizer, and why ours reserves tokens for stages we have not reached yet.

Byte-pair encoding starts from the 256 possible bytes and repeatedly fuses the most frequent adjacent pair into a new symbol.
Open `learn/common/bpe_from_scratch.py`, a sixty-line version you can read in one sitting, and run it on a toy text:

```python
from learn.common import bpe_from_scratch as bpe
text = "low low low low low lower lower newest newest newest newest newest newest widest widest widest"
merges = bpe.train(text, 6)
bpe.encode("lowest", merges)
```

The first merges are `e+s`, then `es+t`, then `l+o`, then `lo+w`: the endings that the three "-est" words share are fused before
anything else, and `"lowest"` comes out as two tokens, `low` and `est`, although the word never appeared in the text. That is the
whole idea, and it explains why BPE handles new words gracefully: it falls back to smaller pieces, and in the worst case to bytes,
so nothing is ever "unknown".

The real tokenizer, `learn/common/tokenizer.py`, does the same on a much larger scale with the fast `tokenizers` library. It is a
byte-level BPE with 8,192 entries trained on training stories only, and nine reserved special tokens: padding, end-of-text, the
user, assistant and end-of-turn markers that chapter 6 will need, and the tool-call markers of chapter 11. On validation stories it
averages 4.15 characters per token, so the sentence "Once upon a time, there was a little girl named Lily." becomes 13 tokens,
the leading space of each word folded into the token (printed as `Ġ`).

Vocabulary size is a budget, and in a small model it is a large one. The embedding matrix has one row per token, so with width 256
and 8,192 tokens it holds 2.1M parameters, which is 41% of the 5.05M-parameter model we train in chapter 4. Chapter 3 shows
the matrix is shared between input and output, so it is counted once, but it still dominates. A bigger vocabulary shortens
sequences and costs capacity; a smaller one does the reverse.

## What you should observe
- The toy merges above, in that order. The first merge is always the globally most frequent pair, and ties resolve deterministically.
- `tokenizers/tinystories-bpe8192.json` has vocab 8,192 and the same sha256 each time you rebuild it from the same data (the run
  record stores it), which is what makes a tokenizer reproducible.

## Exercises
1. Train the toy BPE with 2, 6 and 20 merges on a paragraph of your own. How does `len(encode(text))` change, and when do merges stop helping?
2. Rebuild the real tokenizer with `--vocab 2048` and `--vocab 16384` (`python -m learn.common.prepare ... --vocab N`). Compare the
   average tokens per story and the embedding share of a width-256 model.
3. NCM will need a second, learned tokenizer that maps these tokens to hierarchical codes (chapter 1b, with the NCM arm). Why can
   it not simply replace this one?
