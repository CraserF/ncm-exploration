# Architecture

How the code is laid out, what flows where, and which claim or decision each design choice rests on. Update this file when a
module is added or a shape changes. Status as of 2026-12-07: `learn/` for both arms exists through pretraining; `research/` is empty.

## Repository map

| Path | What | Status |
|---|---|---|
| `ncmlab/` | Harness: `refs.py` (sources and claims, lint, BibTeX, llms.txt), `runs.py` (run records), `cli.py` | working, tested |
| `refs/` | `sources.yaml`, `claims.yaml` (the ledger), generated `llms.txt`, `refs.bib` | 17 sources, 31 claims |
| `learn/common/` | `blocks.py` shared transformer block; `bpe_from_scratch.py`, `tokenizer.py` (text BPE); `data.py`, `prepare.py`, `length_stats.py` | working |
| `learn/ar/` | `model.py`, `train.py`, `evaluate.py`: autoregressive arm | working |
| `learn/ncm/` | `vqvae.py` + `train_tokenizer.py` (stage 1), `generator.py` + `train_generator.py` (stage 2) | working; one 600-step run each, samples are word salad |
| `research/` | Efficient versions of both arms with parity tests | not started (M3) |
| `configs/` | One YAML per run family; the config hash is part of the run id | working |
| `tutorial/`, `notebooks/` | Chapters and Colab notebooks | AR chapters 0-5, NCM chapters 1b, 3b, 4b |
| `docs/` | This file, roadmap, protocol, decisions, notes, dated logs | living |
| `runs/runs.jsonl` | Append-only record of every run, failures included | working |

## Data flow

```
TinyStories text --clean, dedup, decontaminate--> BPE ids (8192) --flat uint16 stream (train.bin, val.bin)
        |                                                   |
        |                                   random 128-token windows (seed, step)
        |                                          |                     |
        |                                    AR model (causal)     NCM tokenizer (stage 1)
        |                                    next-token CE          z -> K code levels -> decoder -> tokens
        |                                                                |
        |                                                  frozen; codes for every window
        |                                                                |
        |                                                  NCM generator (stage 2): predicts level k+1 codes
        |                                                  from the resized reconstruction of levels 0..k
```

Both arms see the same BPE ids and the same 128-token windows. The comparison protocol requires this: 94.3% of validation
stories are longer than 128 tokens [claim:C-OURS-003], so any other window choice would compare windows, not architectures.

## Shared block (`learn/common/blocks.py`)

Pre-norm RMSNorm, rotary positions, grouped-query attention with per-head QK-norm, SwiGLU, no biases. Used by the AR model, the
NCM generator and the NCM tokenizer's decoder, so the arms differ in how they generate and not in the block (decision
2026-12-07). `Attention.forward(x, cos, sin, mask, causal)` takes rotary tables already indexed per position, which is how the
generator restarts positions inside each level. The paper's own block (LayerNorm, GELU, full multi-head attention, biases)
is deliberately not used for results. `PaperBlock` (same file, `make_block` picks it when a config says `block: paper`) reproduces it, with the
released parameter names, so the released weights load by renaming; it exists only for the parity check below.

## Parity with the released checkpoint (`learn/ncm/released.py`, `learn/ncm/parity_released.py`)

The released TinyStories tokenizer and generator (MIT) are loaded into our classes with `block="paper"`: our quantizer, decoder, masks, tied
heads and K-pass sampler running on the authors' weights. Checks, in order: stored mask and level-id buffers equal ours; reconstruction accuracy
by number of levels on real validation openings; teacher-forced code accuracy per level; sampled text. Result and its limits: claim C-OURS-001
(behavioural, not numerical: the released code was read, never run, so there are no reference logits). With the paper block our parameter counts
equal the released ones exactly (36,434,816 and 88,605,707). The check found one bug in our own generate path (the prefix attended to the level
being sampled, which training forbids); `tests/test_ncm_generator.py::test_generation_pass_matches_training_forward` now guards it.

## AR arm (`learn/ar/model.py`)

Token embedding (tied with the output matrix) -> N blocks with a causal mask -> RMSNorm -> logits. Loss: cross-entropy on shifted
targets. The 5.05M-parameter learning config has 2.95M non-embedding parameters; 41.5% of the model is embedding.

## NCM stage 1: the tokenizer (`learn/ncm/vqvae.py`)

| Step | Shape | Notes |
|---|---|---|
| token ids | (B, 128) | |
| embedding + learned position embedding | (B, 128, d) | the encoder has no attention: position enters only here [claim:C-NCM-016] |
| GroupNorm(8), no affine | (B, 128, d) | statistics mix positions (released code) |
| quantizer, level k = 0..K-1 | codes (B, l_k) | residual -> down-sample to l_k -> nearest code -> up-sample -> Phi -> add to z_hat |
| decoder: modern block(s), bidirectional, RoPE | (B, 128, vocab) | cross-entropy against the input tokens |

Quantizer details [claim:C-NCM-017]: area pooling to l_k (level 0 uses a learned strided-convolution cascade initialised to
average-pooling), linear interpolation back to 128, Phi = 0.5 h + 0.5 conv3(h) per level, EMA codebooks (decay 0.95, updated
before the lookup, no gradient), straight-through at level 0 only, loss mean over levels of 0.25 mse(sg[z_hat_k], z) +
mse(z_hat_k, sg[z]). Fine-level dropout: one coin per forward call; when it fires the decoder sees the cumulative
reconstruction through a random level below the last (`fine_drop_loss_on: full` keeps the VQ terms on the whole hierarchy, as the
released code does). Area pooling is a matrix multiply (`area_resize`), tested against `F.interpolate`, because MPS cannot pool
non-divisible sizes. At the paper's TinyStories configuration the tokenizer has 36,430,592 parameters [claim:C-OURS-005].

## NCM stage 2: the generator (`learn/ncm/generator.py`)

Training sequence: `[prefix (1) | level 1 (8) | level 2 (16) | ... | level 11 (128)]` = 641 positions. Position j of level k+1
holds the cumulative reconstruction through level k, area-resized to l_{k+1} positions, linearly projected, plus a learned
level embedding. Attention is block-diagonal: a level sees the prefix and itself. Rotary positions restart at 0 in each block.
The head of level k+1 is tied to that level's frozen codebook: logits = exp(s) * (2 z.E - |E|^2) / mean|E|^2, which is a softmax
over negative squared distance, so predicting a code means pointing at a code vector [claim:C-NCM-018].

Loss: sum_k w_k * (cross-entropy summed over level k's positions), w_k = l_k^-alpha / sum_j l_j^(1-alpha); alpha = 0 is the
plain mean over positions, the ELBO weighting [claim:C-NCM-010], [claim:C-NCM-011]. Corruption: conditioning codes are
replaced by uniform draws from the same codebook at a rate falling linearly from 0.75 to 0.25 across levels (mean 0.5 as in the
paper; the exact schedule is our choice). Level 0 (one code) is not modelled: a unigram over level-0 codes, counted during
training, supplies it at inference.

Generation: draw the level-0 code from the unigram; for k = 0..K-2 add the level's contribution to z_hat, resize, run one pass
over the prefix and that level's positions, sample all positions of level k+1 independently. Decode z_hat with the tokenizer's
decoder and take the argmax token. That is 11 generator passes plus one decoder pass for K = 12.

## Not yet built

`research/` versions, SFT onward. Gen-PPL is built (`learn/common/genppl.py`) and calibrated on the released checkpoint only; it has not yet scored a model we trained. See `docs/roadmap.md`.
