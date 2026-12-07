# Chapter 4b: training the NCM generator

Training the generator is chapter 4 again with three things changed: the loss counts levels, the inputs are deliberately damaged, and
the data passes through a second, frozen model before the generator ever sees it. Each of the three explains something about NCM
that the autoregressive loop hides.

Start with the data. Each step draws 128-token windows exactly as before, but they go straight into the trained tokenizer from
chapter 1b, which returns twelve levels of codes; the generator trains on those, not on text. The tokenizer is frozen and never
sees a gradient (`train_generator.py` loads it with `requires_grad_(False)`), so the generator can only ever be as good as the
tokenizer's codes allow. Everything in this chapter was trained on the 600-step tokenizer, whose coarse levels carry little, and that
limit is built into every number below.

The loss is the next change. There are eleven target levels with 8, 16, ..., 128 positions, and the question is how much each should count. The paper
weights level k by l_k^(-alpha), normalised, and finds the choice is not critical [claim:C-NCM-011]; we use alpha = 0, where every
position counts equally and the loss is the plain mean cross-entropy over all 640 positions. The test
`test_alpha0_loss_is_mean_cross_entropy_over_all_positions` checks this against a hand computation. It also means the level with 128
positions contributes 128/640 = 20% of the loss and the level with 8 positions 1.3%, which matters when you read the per-level numbers.

The third change is corruption. At inference the generator conditions on codes it sampled itself, and those are imperfect; if it was
trained only on perfect codes, one early mistake would be treated as truth by every later level. So during training each conditioning
code is replaced, with some probability, by a random entry of the same codebook (75% of the first level's codes down to 25% of the
last conditioning level's, a mean of 50% as the paper states, with the exact schedule our own guess because the paper does not give it).
The targets stay clean. The generator learns to predict the true codes from damaged evidence.

Run it, after chapter 1b has produced a tokenizer: `python -m learn.ncm.train_generator --config configs/ncm_gen_learn_tiny.yaml`.
A 4.0M-parameter generator (width 256, four layers) on top of the frozen 12.4M tokenizer trains for 600 steps in 8.1 minutes on a laptop:

```
step    100 loss 5.570 val_ce 5.541 acc[first,mid,last] 0.00/0.05/0.23
step    300 loss 4.888 val_ce 4.686 acc[first,mid,last] 0.01/0.15/0.67
step    600 loss 4.614 val_ce 4.370 acc[first,mid,last] 0.03/0.18/0.76
```

The three accuracies are for the first target level (8 positions), a middle one, and the last (128 positions). The pattern is the
interesting part. The last level is easy, 76% right, because by then the reconstruction already contains nearly everything and the
final codes are close to determined. The first levels are nearly impossible: 3% for the first. They are the hard part for a reason you
can feel: the generator must guess a rough shape for the whole block from almost nothing. One number breaks the pattern: the level
with 64 positions scores 37%, well above its neighbours at 18% and 21%, and we do not know why. A guess worth testing is that 64 divides
128 evenly while 52, 76, 92 and 108 do not, so its pooling aligns with token pairs; that is a hypothesis, not a result.

Then read what the model writes. The first sample, produced after those 600 steps:

> No said, ship was too. does not finally Ben Ben block. life and the the accidentally and grabbed was She.

It is word salad with the right vocabulary: names, small words, children's-story nouns, a sentence-final period in plausible places, and
no order. Its mean unigram entropy is 3.98 nats against 4.07 for real 128-token windows, so a diversity statistic would pass it. That is
the whole case for measuring generated text with a reference language model as well as entropy, and it is why the comparison protocol
asks for both (Gen-PPL against a fixed reference LM is not built yet). Do not read anything about NCM into this run. It is one seed, 600
steps, a 4M-parameter generator and a tokenizer whose coarse levels barely work; it shows that the pipeline runs end to end and that
the generator learns the fine levels first. It tells us nothing about what NCM can do at scale, or how it compares with the AR model.

## What you should observe
- Accuracy rising with level index: the last level far above the first, at every checkpoint.
- Validation code cross-entropy falling every evaluation (5.54 -> 4.37 here) while the samples stay ungrammatical.
- `ncm-learn-pretrain-s0-dc0beaba` in `runs/runs.jsonl` with the tokenizer checkpoint's sha256 recorded.

## Exercises
1. Set `corrupt: false` and train again. Does teacher-forced accuracy change? Does anything change in the samples? (Corruption matters most at sampling time, so the teacher-forced number may mislead you.)
2. Set `alpha: 1.0`. Which levels now dominate the loss, and does the first-level accuracy move?
3. Train the generator on a tokenizer checkpoint from 100 steps and from 600 steps. How much of the ceiling is the tokenizer's?
4. Compute the unigram entropy of an AR sample from chapter 4 and compare. Then write down why entropy alone cannot rank the two.
