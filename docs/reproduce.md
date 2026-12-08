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

## 6. Parity with the released TinyStories checkpoint

```sh
uv pip install --python .venv/bin/python regex
# download hazyresearch/ncm-checkpoints at revision 171e156fdf51d73e5013087e8eb45eb68c31fd39, subfolder tinystories/, into a directory
# OUTSIDE the repo (about 580 MB: tokenizer.pt, generator.pt, config.yaml, the two BPE pickles)
.venv/bin/python -m learn.ncm.parity_released --ckpt-dir /path/to/tinystories --windows 128 --samples 8
```

Expected (CPU, about 1 minute): mask and level ids equal; tokenizer reconstruction accuracy 0.107 / 0.163 / 0.79 / 0.995 / 1.000 from 1 / 2 / 6 /
11 / 12 levels; teacher-forced code accuracy 0.00 at the first level rising to 0.92 at the last; eight coherent but imperfect TinyStories texts
(local word slips, such as "to Ben her new doll"). Sampling is seeded, but the exact text may differ across torch versions. The run is appended to
`runs/runs.jsonl` with the file hashes. Not shown here: logit-level equality (see section 7 for generative perplexity).

## 7. Gen-PPL calibration on the released checkpoint

```sh
# download openai-community/gpt2-large (MIT, revision 32b71b12, safetensors only) into its own directory OUTSIDE the repo (about 3 GB)
PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4 \
.venv/bin/python -m learn.ncm.genppl_released --ckpt-dir /path/to/tinystories --ref-dir /path/to/gpt2-large \
    --device mps --gen-batch 16 --score-batch 8 --ref-dtype float16
```

Expected (MPS, about 4 minutes, a 16 GB Mac): five seeds, 256 samples each, mean Gen-PPL 15.27 +/- 0.25 (sd over seeds), entropy 3.964; real
validation openings 6.82. Paper Table 8: NCM 15.41, Data 9.67 (text-extracted values). Seeds are honoured on MPS through the global stream;
the same seed and batch size give the same number. The default `--gen-batch 64` with fp32 reference weights drove a 16 GB machine into swap:
do not use it there. `--ref-dtype float32` is the released setting; fp16 gave the same real-text value to two decimals.

## 8. Sizing probe

```sh
.venv/bin/python -m learn.ncm.sizing_probe --device mps --sizes 256:4:4 384:6:6 512:8:8 768:12:12 --batches 4
```

Expected (Apple M4, MPS, fp32, about 3 minutes): the NCM generator step takes 5.66 / 5.32 / 5.09 / 4.72 times the AR step at the four sizes, for 5.01 times
the positions; the 768 x 12 generator needs about 5 GB at batch 4 and does not fit at batch 8 under `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6` (set
`PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4` with it). On a GPU use `notebooks/03_sizing_probe.ipynb` (bf16, batch sweep, optional `torch.compile`); an out-of-memory
batch is recorded as an error row, and a crash is recorded as a failed run.

## Not verified

- **Colab.** `notebooks/01_ar_pretrain.ipynb`, `02_ncm_train.ipynb` and `03_sizing_probe.ipynb` are written but never executed on Colab, and `REPO_URL` is a placeholder because the repo
  is not hosted anywhere yet. Treat the notebook as untested until a run record from Colab exists.
- **Determinism on GPUs.** Resume is bit-exact on CPU only; CUDA and MPS kernels are not bitwise repeatable.
- **Gen-PPL** is calibrated on the released checkpoint only (section 7); it has not scored a model we trained. Parity with the released checkpoint is behavioural only (section 6).
- Seeds: all runs above use seed 0 only.
