# Chapter 1b: the NCM tokenizer, a dictionary of meanings

Chapter 1 gave the model a vocabulary: 8,192 pieces of text, each with an id. NCM adds a second layer on top, and the reason is
worth feeling before the mechanism. An autoregressive model commits to the first word of a story before it knows how the story will
end. NCM wants to commit to the *gist* first, a rough sketch of the whole block, and then fill in detail. For that it needs a
representation of a block of text in which the first few numbers carry the overall shape and later numbers carry refinements.
Learning that representation is the job of the multiscale tokenizer, and you train it before the generator ever exists.

Picture a block of 128 tokens as 128 vectors, one per position. The tokenizer looks at all of them and answers in twelve rounds.
Round zero compresses the whole block into a single vector and snaps it to the nearest entry of a codebook, a table of 1,024
learned vectors (4,096 in the paper). That is one code, one number, for the whole block. Round one looks at what round zero
failed to explain, compresses *that* residual to eight positions and snaps each to a codebook entry. Round two does the same at 16
positions, then 24, 32, 40, 52, 64, 76, 92, 108 and finally 128, where every position gets its own code. After each round the
snapped vectors are stretched back to 128 positions and added to a running reconstruction, and the next round only has to explain
what is still missing. A small decoder then reads the final reconstruction and tries to write the original tokens back. Training
asks one thing of all this: that the decoder gets the text right.

The codebooks are the unusual part. They are not trained by gradient descent. Each entry is instead pulled toward the average of
the vectors that chose it, with a slow-moving average (decay 0.95), which is why `quant.codebooks` is frozen from the optimiser's
point of view and why you can watch it learn by printing the share of entries used. Gradients reach the encoder by a shortcut
called the straight-through estimator, which pretends the snapping step was the identity; in the released code that shortcut
exists at level zero only, with a comment that higher levels diverge within about a hundred steps. To keep the decoder from relying
on the fine levels, the tokenizer sometimes hands it a truncated reconstruction, cut after a random level, so the coarse levels
must carry as much as they can. That is "fine-level dropout", and in our runs it makes the training loss spike on the steps where it
fires, which looks alarming and is expected.

Run it. `configs/ncm_tok_learn_tiny.yaml` trains a 12.4M-parameter tokenizer (width 256, 1,024 codes per level, the paper's twelve
levels) for 600 steps in about three minutes on a laptop:

```
step    100 ... val_ce 1.776 L1=0.068 L2=0.068 L6=0.207 L11=0.525 L12=0.754 codes 0.02
step    300 ... val_ce 0.301 L1=0.050 L2=0.058 L6=0.287 L11=0.730 L12=0.965 codes 0.37
step    600 ... val_ce 0.153 L1=0.063 L2=0.083 L6=0.364 L11=0.870 L12=0.981 codes 0.47
```

Read the columns as token accuracy on held-out blocks when the decoder is given only the first 1, 2, 6, 11 or all 12 levels. With all
twelve the tokenizer rebuilds 98.1% of tokens. With six, 36%. With one or two, almost nothing: 6% and 8%. After 600 steps the
coarse levels have not learned to carry the gist, and that is the interesting thing to watch as training lengthens, because the whole
approach depends on those early rounds becoming informative (whether they do is an open question for this project, not a
known result). Notice also that only 2% of codebook entries were in use at step 100 and 47% at step 600; a tokenizer whose
codebooks collapse to a few entries has thrown most of its capacity away.

At the paper's size (width 384, 4,096 codes) the tokenizer has 36.4M parameters, and with this project's modern decoder block the
count lands within 0.012% of the paper's [claim:C-OURS-005]. Most of it is not the decoder: 18.9M parameters are codebooks, which no
optimiser touches.

## What you should observe
- `pytest tests/test_ncm_vqvae.py`: codes alone rebuild the decoder's input exactly; pooling matches PyTorch's; codebooks move only in training.
- Accuracy rising with the number of levels used, at every checkpoint.
- Codebook use well above a few percent by the end.

## Exercises
1. Train for 2,000 steps. Does the accuracy from the first 6 levels move more than the accuracy from all 12? Write down your guess first.
2. Set `fine_drop_prob: 0` in the config and compare accuracy from 6 levels. What did the truncated reconstructions buy?
3. The encoder is an embedding table and a position table with no attention. What would you lose if it also had no position table?
