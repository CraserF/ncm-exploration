# Chapter 3: the model

A modern small language model is a short list of ideas, each added because the plain transformer of 2017 trained badly or wasted
capacity without it. `learn/ar/model.py` has all of them in about 150 lines, and the way to learn them is to read the file next
to its tests, because every idea has a test that fails without it.

The model embeds tokens, passes them through a stack of blocks, normalises, and projects back to a score for every vocabulary entry.
Inside a block, attention lets each position read the ones before it and a feed-forward layer processes each position on its own;
both are added to a residual stream rather than replacing it, and both are preceded by RMS normalisation ("pre-norm"), which keeps
deep stacks trainable. Position enters through rotary embeddings: instead of adding a position vector, the model rotates pairs of query
and key channels by an angle proportional to position, so the attention score depends only on the *distance* between two tokens. The
test `test_rope_preserves_norm_and_is_relative` checks exactly that: shifting both positions by the same amount leaves the score unchanged.
Attention uses fewer key/value heads than query heads (grouped-query attention) to save memory, normalises queries and keys per head
to keep the scores bounded, and the feed-forward layer is gated (SwiGLU). The input embedding and the output projection are one shared matrix.

Causality is the property everything depends on: the prediction at position *t* may use only positions up to *t*. A test changes the
last six tokens of a sequence and asserts that the logits at the earlier positions do not move. If that test ever fails, training loss
will look wonderful and the model will be useless, because it is reading the answer.

Two numbers tell you the model is wired correctly before any training. An untrained model should assign roughly equal probability
to every token, so its loss should be close to ln(8192) = 9.01; ours starts at 9.02. And its parameter count should match your
arithmetic: width 256, four layers, vocabulary 8,192 gives 5.05M parameters, of which the embedding is 2.10M and the rest 2.95M.
One trap came up while writing the tests: with tied embeddings, scoring a sequence against *itself* does not give ln V at
initialisation, because the output matrix is the input matrix and a token's own embedding scores itself highly. The test uses
independent random targets. Tying has consequences that show up in the strangest places.

## What you should observe
- `pytest tests/test_ar_model.py`: causality, masking, tied-weight counting, RoPE relativity, greedy-generation determinism all pass.
- First-step loss ≈ 9.0 for vocabulary 8,192.

## Exercises
1. Set `kv_heads` equal to `heads` and count parameters and attention memory. What do you save with 2 key/value heads?
2. Remove the QK-norm and train for 300 steps at learning rate 3e-3. Does anything change? (Run it on one seed and distrust your answer.)
3. minimind-3 is 64M parameters at width 768 and 8 layers with a 6,400-token vocabulary. Compute its embedding share and compare with ours.
