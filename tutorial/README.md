# Tutorial: learn the LLM process by building it small

You will build a small language model end to end, then rebuild the pipeline around a very different kind of generator, NCM,
and see which lessons survive the change. Each chapter has the same shape: a short story of why the stage exists, a pointer
to the minimind file that implements it, a Colab notebook that runs it on a budget of minutes, "what you should observe"
checkpoints so you can tell it worked, and exercises. Chapters for NCM repeat the stage and end with what changed.

Status: chapters 0-5 written for the autoregressive arm from real runs (M1); NCM chapters 1b, 3b and 4b written from real runs. NCM sections and later chapters follow the milestones (docs/roadmap.md).

| Ch | Stage | You learn | AR (minimind-style) | NCM | Milestone |
|---|---|---|---|---|---|
| 0 | How this project keeps its promises | sources, claims, run records | yes | yes | M0 |
| 1 | Tokenizer | BPE, vocabulary size vs embedding cost | yes | BPE plus multiscale VQ | M1, M2 |
| 2 | Data | cleaning, dedup, shards, packing, licences | yes | fixed-length blocks | M1 |
| 3 | The model | decoder block, attention, RoPE, norm, parameter count | yes | generator over levels | M1, M2 |
| 4 | Pretraining | loss, optimiser, schedule, mixed precision, resume | yes | level-weighted loss, code corruption | M1, M2 |
| 5 | Evaluation | perplexity, generation quality, entropy, seeds | yes | gen-PPL, NFE, wall-clock | M1, M2 |
| 6 | SFT | chat template, label masking | yes | prefix conditioning | M4 |
| 7 | LoRA | low-rank adapters | yes | generator adapters | M5 |
| 8 | Distillation | teacher and student | same-architecture | across architectures | M6 |
| 9 | Preference optimisation | DPO | yes | code-likelihood proxy | M7 |
| 10 | Reinforcement learning | rollouts, rewards, GRPO | yes | K-pass rollouts | M7 |
| 11 | Tool use | structured calls, exact-match evaluation | yes | exact strings under coarse-to-fine | M8 |
| 12 | Serving and cost | KV cache, NFE vs wall-clock, what a run costs | yes | yes | M3 |
| 13 | Writing it up | claims to paper, reproduction package | yes | yes | M9 |

Chapter files will be `NN-name.md` here; notebooks live in `notebooks/` and open in Colab from the chapter's first line.

- [Chapter 0: how this project keeps its promises](00-how-this-project-works.md)
- [Chapter 1: the tokenizer](01-tokenizer.md)
- [Chapter 1b: the NCM tokenizer](01b-ncm-tokenizer.md)
- [Chapter 2: data](02-data.md)
- [Chapter 3: the model](03-the-model.md)
- [Chapter 3b: the NCM generator](03b-ncm-generator.md)
- [Chapter 4: pretraining](04-pretraining.md)
- [Chapter 4b: training the NCM generator](04b-ncm-training.md)
- [Chapter 5: evaluation](05-evaluation.md)
