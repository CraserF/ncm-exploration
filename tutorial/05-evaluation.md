# Chapter 5: evaluation

A training loss tells you the model fits the data it is shown; evaluation asks whether it does anything useful on data it has never
seen, and the main lesson of this chapter is how much a single number hides. For an autoregressive model the natural measure is
perplexity on held-out text, the exponential of the average negative log-likelihood per token. A model that guesses uniformly
among 8,192 tokens has perplexity 8,192; ours scores 79 after 50 steps and 20.4 after 300, which can be read as "as uncertain as
choosing among about twenty equally likely tokens at every position."

Perplexity is exact for this architecture, and that is both its strength and its trap. It is comparable only between models that
share a tokenizer and a held-out set, because a model with a bigger vocabulary spreads the same text over fewer, harder tokens. And
it will not exist for every model in this project: the NCM generator (built in the NCM arm of this tutorial) produces codes, not tokens, and has no exact text
likelihood, only a lower bound (claim C-NCM-010). To compare the two arms we will need measures that do not depend on the
architecture, namely the quality of generated text under a fixed reference model, the diversity of samples, and the cost of making them.

That is why the run record keeps the samples next to the number. Two stories from the same 82-second run read fluently and mean nothing,
and the validation perplexity cannot tell you that; a person reading ten samples can. When a number moves, read some text.

One last habit: never trust a difference you observed once. The seed changes the initialisation and the data order, and small models
fail to learn some skills on some seeds and not others. The research track repeats every comparison across seeds and keeps the runs that fail;
here, as in the tutorial's other smoke tests, treat the figures as demonstrations of the method.

## What you should observe
- `val_ppl` in `outputs/ar_learn_tiny/log.jsonl` at each evaluation step, falling monotonically in the smoke run.
- Sampled text in the run record: grammatical fragments, repeated characters, no plot.

## Exercises
1. Evaluate the same checkpoint on windows of 64 and 256 tokens. Why does perplexity differ, and what does that say about comparing numbers from different context lengths?
2. Train a second tokenizer with vocabulary 4,096 and compare perplexities. Is a lower number better?
3. Write down what you would need to measure to claim that one architecture is better than another at generating stories.
