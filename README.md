# NCM through the full LLM pipeline

Research project. Take Next-Concept Modeling (NCM, [@ncm-paper]), a non-autoregressive coarse-to-fine text
generator, and put it through every stage that a small autoregressive LLM goes through in
[minimind](https://github.com/jingyaogong/minimind) [@minimind-repo]: tokenizer, pretraining, SFT, LoRA,
distillation, preference optimisation, reinforcement learning and tool use. Compare it with an autoregressive
baseline at each stage. Keep every source, claim and run traceable so the work can be published and reproduced.

Status: **M0 (harness) and M1 (autoregressive `learn/` arm) done locally. M2 (NCM `learn/` arm) nearly done: tokenizer and generator train, and our inference code reproduces the released TinyStories checkpoint behaviourally; the Gen-PPL scorer is calibrated on the released checkpoint (NCM row matches the paper, Data row does not); the sizing probe has measured step cost only (an NCM step is about 5x an AR step), and the `research/` versions are not built. Both Colab notebooks are written but unrun.** Plan: [`docs/roadmap.md`](docs/roadmap.md).

## Three deliverables

| Deliverable | Where | State |
|---|---|---|
| A tutorial that teaches the LLM process by doing it small (autoregressive first, then NCM) | [`tutorial/`](tutorial/README.md), [`notebooks/`](notebooks/) | chapters 0-5 (AR arm), 1b/3b/4b (NCM) |
| Two implementations of each model: a readable, simplified *learn* version and an efficient *research* version with the full techniques | [`learn/`](learn/) (AR done, NCM through pretraining), `research/` (from M3) | in progress |
| A research harness: source registry, claims ledger, run records, generated `llms.txt` and BibTeX | [`refs/`](refs/), [`ncmlab/`](ncmlab/), `runs/` | working |

## The novelty we are after

NCM has not been through the post-training half of the pipeline. We study three things, each compared with an
autoregressive model: **fine-tuning** (SFT, LoRA, preference optimisation, RL), **cross-architecture distillation**
(an autoregressive teacher into an NCM student and the reverse) and **tool-use training**. The reasoning and the
risks are in [`docs/roadmap.md`](docs/roadmap.md) and [`docs/comparison-protocol.md`](docs/comparison-protocol.md).

## Run the AR learn arm (about 5 minutes of data prep, 80 seconds of training on Apple silicon)

```sh
uv pip install --python .venv/bin/python torch numpy tokenizers huggingface_hub pyarrow
NCM_DATA=data .venv/bin/python -m learn.common.prepare --train-shards 1 --max-train-stories 200000 --tok-stories 50000
.venv/bin/python -m learn.ar.train --config configs/ar_learn_tiny.yaml     # resumes if interrupted
```

## Harness in one minute

```sh
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python pyyaml pytest
.venv/bin/python -m pytest -q                 # harness tests
.venv/bin/python -m ncmlab.cli check          # lint sources, claims, doc citations and run records
.venv/bin/python -m ncmlab.cli refs build     # regenerate refs/refs.bib and refs/llms.txt
.venv/bin/python -m ncmlab.cli refs report    # how well verified is everything we cite?
```

Rules that make the record trustworthy (details in [`CLAUDE.md`](CLAUDE.md)):

- Every source has a verification status (`UNVERIFIED` to `REPRODUCED`) and says exactly what was read.
- Every number we lean on is a claim in `refs/claims.yaml`. A claim marked `spot-checked` must cite a source read at
  `PDF-READ`/`CODE-READ` or stronger, and a claim marked `reproduced` must list run ids.
- In documents, cite with `[@source-id]` and `[claim:C-ID]`; the linter fails on unknown ids.
- Every run (including failed and censored ones) appends one record to `runs/runs.jsonl`: config hash, git commit,
  environment, seed, metrics, cost and the claims it supports.

## Documentation

| Read this | For |
|---|---|
| [`docs/architecture.md`](docs/architecture.md) | Repository map, data flow, shapes, what each design choice rests on |
| [`docs/reproduce.md`](docs/reproduce.md) | Commands and expected numbers for everything that exists, and what has not been verified |
| [`tutorial/`](tutorial/README.md) | Learn-by-doing chapters (AR chapters 0-5; NCM chapters 1b, 3b, 4b) |
| [`docs/roadmap.md`](docs/roadmap.md), [`docs/comparison-protocol.md`](docs/comparison-protocol.md), [`docs/decisions.md`](docs/decisions.md) | Plan, draft pre-registration, who decided what |
| [`docs/notes/`](docs/notes/) | Reading notes: NCM paper and code spec, minimind, efficiency accounting |
| [`docs/log/`](docs/log/) | Dated log of what was done and what went wrong |
| [`refs/llms.txt`](refs/llms.txt) | Generated index of sources and claims for LLM tools |

## Compute

Google Colab Pro. Every training script must resume from checkpoints on Drive and write its run record at the end.
Sizes target the minimind scale (about 64M parameters) and are config knobs.

## Licences and attribution

See [`THIRD_PARTY.md`](THIRD_PARTY.md). Our code is Apache-2.0 (see `LICENSE`; the copyright holder line is still blank).
