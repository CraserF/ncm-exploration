# Reproducing what exists

Every command below was run on 2026-12-07 on an Apple M4 Mac mini (MPS, Python 3.12, torch 2.15.0) unless marked **not run**.
Numbers are single-seed learning-track results, useful to confirm that your setup works and nothing more. Headline results will
come from `research/` with at least five seeds near any decision threshold, and none exist yet.

## Setup

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python pyyaml pytest torch numpy tokenizers huggingface_hub pyarrow
.venv/bin/python -m pytest -q                    # 40+ tests, a few seconds, CPU
.venv/bin/python -m ncmlab.cli check             # 0 errors expected; warnings about uncited sources are normal for now
```

## 1. Data and the text tokenizer (about 5 minutes, network needed)

```sh
NCM_DATA=data .venv/bin/python -m learn.common.prepare --train-shards 1 --max-train-stories 200000 --tok-stories 50000
```

Expect (`manifests/tinystories-vocab8192.json`): dataset `roneneldan/TinyStories` at revision `f54c09fd...`, licence
CDLA-Sharing-1.0, 200,000 train stories (44,329,539 tokens), 21,990 validation stories (4,692,183 tokens), 2,500 within-train
duplicates, 45 empty rows and 700 train stories identical to validation stories dropped [claim:C-OURS-004]. The BPE is
deterministic: sha256 prefix `0d536e6f2cb1` for `tokenizers/tinystories-bpe8192.json`. A different hash means different
data or library versions; stop and find out why before comparing any result.

```sh
.venv/bin/python -m learn.common.length_stats --stream data/tokenized/val.bin     # mean 212, median 185, 94.3% > 128 [claim:C-OURS-003]
```

## 2. AR arm (80 seconds)

```sh
.venv/bin/python -m learn.ar.train --config configs/ar_learn_tiny.yaml
```

Expect 5.05M parameters, first-step loss near 9.0 (ln 8192), validation perplexity about 79 at step 50 and about 20 at step 300.
Interrupt with Ctrl-C and rerun to see `resumed from step N`; CPU resume is bit-exact (tested).

## 3. NCM tokenizer (about 3 minutes)

```sh
.venv/bin/python -m learn.ncm.train_tokenizer --config configs/ncm_tok_learn_tiny.yaml
```

Expect 12.38M parameters and, at step 600, held-out token accuracy of about 0.98 when decoding from all 12 levels and about 0.36
from the first 6. Codebook use climbs to roughly half. The checkpoint `outputs/ncm_tok_learn_tiny/ckpt.pt` is the input of step 4.

## 4. NCM generator (about 10 minutes on MPS)

```sh
.venv/bin/python -m learn.ncm.train_generator --config configs/ncm_gen_learn_tiny.yaml
```

Needs step 3's checkpoint (its sha256 is stored in the run record). See `tutorial/04b-ncm-training.md` for the numbers this produced.

## 5. Records

`runs/runs.jsonl` gains one line per run with config, config hash, git commit, dirty flag, environment, metrics and samples. `python
-m ncmlab.cli runs lint` validates them. Run ids end with the config hash, so a changed setting is a new run.

## Not verified

- **Colab.** `notebooks/01_ar_pretrain.ipynb` is written but never executed on Colab, and `REPO_URL` is a placeholder because the repo
  is not hosted anywhere yet. Treat the notebook as untested until a run record from Colab exists.
- **Determinism on GPUs.** Resume is bit-exact on CPU only; CUDA and MPS kernels are not bitwise repeatable.
- **Parity with the released NCM checkpoint** (claim C-OURS-001) and **Gen-PPL** against a reference language model: not built yet.
- Seeds: all runs above use seed 0 only.
