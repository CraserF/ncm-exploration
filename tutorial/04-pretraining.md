# Chapter 4: pretraining

Pretraining is the stage that does nearly all the learning, and it is simpler than its reputation: show the model a window of
tokens, ask it to predict each next token, measure how surprised it was, and nudge the weights to be less surprised next time.
`learn/ar/train.py` is that loop in one file, and the careful parts are the ones that keep it honest.

Each step draws a batch whose contents are a pure function of the seed and the step number. That sounds like a detail until a Colab
session disconnects at step 4,000 of 10,000: a resumed run then sees exactly the data it would have seen, so the interruption leaves
no trace in the result. The test `test_resume_is_bit_exact` runs ten steps straight through, runs five, stops, resumes, and asserts the
two final weight sets are identical to the last bit (on CPU; GPUs are not bitwise repeatable even without pausing). The same
discipline governs the learning rate, which warms up linearly and decays along a cosine to a tenth of its peak, computed from the
step alone so there is no scheduler state to lose. AdamW applies weight decay to the matrices only, gradients are clipped to a norm
of 1, a non-finite loss stops the run and is *recorded as failed* rather than hidden, and checkpoints are written to a temporary file
and renamed so a crash cannot leave half of one.

Run it. On a laptop with Apple silicon, the 5M-parameter configuration, `configs/ar_learn_tiny.yaml`, finishes 300 steps in 82
seconds at about 15,800 tokens per second. The training loss falls from 9.02 to 3.28 and the validation perplexity from 79 to 20.4:

```
step     50 loss 4.717 val_ppl 79.32
step    100 loss 3.809 val_ppl 37.16
step    200 loss 3.424 val_ppl 23.73
step    300 loss 3.282 val_ppl 20.37
```

and the model, after 1.2M training tokens, writes text with the shape of a children's story and none of its sense ("The little girl
smiled and said, 'Don't worry, I don't like your friend.'"). That is a single seed of a smoke-test configuration, which is enough to
show the loop works and nothing more.

When the run ends it appends one line to `runs/runs.jsonl`: configuration and its hash, git commit, whether the tree was dirty, the
device, the metrics and the samples. The run's name ends with the configuration hash, so editing a setting yields a new run and not a
silent continuation of the old one.

## What you should observe
- Loss begins near ln 8192 = 9.0 and falls fastest in the first hundred steps, then slowly.
- `python -m ncmlab.cli runs lint` passes; `runs/runs.jsonl` has a `smoke` record for the run.
- Interrupt with Ctrl-C and rerun the command: it prints `resumed from step N`.

## Exercises
1. Double the learning rate and halve it. Which run reaches the lower validation perplexity at step 300, and would you trust that with one seed?
2. Remove gradient clipping and raise the learning rate until the loss goes non-finite. What does the run record say?
3. `batch_for` seeds a generator from `(seed, step, micro)`. What would break resumability if it used a global random state instead?
