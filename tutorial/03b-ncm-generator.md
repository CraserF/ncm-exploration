# Chapter 3b: the NCM generator, writing in rounds

With a trained tokenizer, a block of text is twelve layers of codes, from one code at the top to 128 at the bottom. The generator's
job is to *write* such a hierarchy from scratch, and you will notice it looks nothing like the decoder-only model of chapter 3. It
does not predict the next token. It predicts a whole level at once, given everything the earlier levels already say.

Here is the training sequence for one block. After level zero is known, we ask what the reconstruction looks like so far, squeeze that
128-position picture down to 8 positions, and that becomes the generator's view of level one. After level one is known the picture is
sharper; squeeze it to 16 positions for level two; and so on to 128. Concatenate these views and you have a sequence of 641 positions:
a one-position prefix and then 8, 16, 24, ..., 128 positions for each level in turn, 640 in all. The model must output, at every
position, which codebook entry the tokenizer chose there. All eleven levels are learned in a single pass, which is what makes
training cheap relative to what it teaches.

Two details keep the levels honest, both visible in `learn/ncm/generator.py`. Attention is *block-diagonal*: a position may look at
the prefix and at the other positions of its own level, but never at another level. If it could, the model would be reading the
answer for level five from the question of level six, because each level's input already contains the earlier levels. The test
`test_levels_do_not_see_each_other_but_all_see_the_prefix` changes one level's input and checks that every other level's output
stays put. And rotary positions restart at zero inside each level, so position 3 means "the fourth of this level's positions"
wherever the level sits in the sequence.

The output layer is the other surprise. A normal language model has a free matrix mapping hidden states to vocabulary scores. Here,
the head for each level is tied to that level's frozen codebook: the hidden state is projected into the tokenizer's latent space
and each candidate code is scored by its negative squared distance from the projection, with a learned temperature. Predicting a
code means pointing at a place in latent space and letting the nearest code win (the test `test_head_logits_are_distance_softmax`
checks the arithmetic: most probable code equals nearest code). It ties what the generator can say to what the tokenizer can decode.

Generating runs the rounds in sequence. Draw the single level-zero code from a table of how often each code occurred in training
(the generator does not model that level at all). Then, eleven times: add the latest level's contribution to the reconstruction,
squeeze it to the next level's length, run one pass of the network over the prefix and that level's positions, and sample *every
position of the level independently, in parallel*. When the last level is in, the tokenizer's decoder turns the reconstruction into
tokens. An autoregressive model needs 128 sequential steps for 128 tokens; this needs eleven passes and one decode.

That is not the same as needing less work, and the tutorial is not hiding it. Each training block is 641 positions to the AR model's
128, about five times the trunk computation at equal width and depth, and generation processes 640 positions where the AR model
processes 128 [claim:C-OURS-006]. What NCM offers is fewer *sequential* steps, which pays at small batch sizes and may not pay when the
GPU is saturated. Which of those it is, in this setting, is something the project measures later (docs/notes/efficiency-accounting.md)
and does not assume.

The generator uses the same block code as the autoregressive model (`learn/common/blocks.py`), so reading chapter 3 first is the
fastest way into this one. What differs is the mask (block-diagonal, not causal), where positions start, and the head.

## What you should observe
- `pytest tests/test_ncm_generator.py`: the mask layout, level isolation, tied-head arithmetic, loss weights, corruption rates and generation shapes all pass.
- The first-step loss of the tiny config is 6.37, a little *below* ln(1024) = 6.93, the chance level for picking one of 1,024 codebook entries uniformly. A model that knows nothing should not beat chance.

## Exercises
1. Print `GenConfig(...).target_len` for the paper's schedule and check it is 640. Then compute the ratio to 128.
2. Change one level's input and confirm, with the test as a template, that the *prefix* still reaches every level.
3. Explain the 6.37. Hint: the head scores a code by 2 z.E - |E|^2, so what does an untrained projection (z near zero) prefer, and are all codes equally common in the data? Check your answer by printing the initial softmax's entropy.
4. The level-zero code comes from a unigram table. What would you lose by having the generator predict it as well? (Think about what the prefix is for.)
