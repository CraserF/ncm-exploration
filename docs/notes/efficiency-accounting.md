# Efficiency accounting (derived, with one device measurement at the end)

Written 2026-12-07 before any benchmark. Everything below is arithmetic from the verified level schedule
[claim:C-NCM-018] and our configs; the measured numbers belong to M3 and will replace it.

## Positions processed per 128-token sample

| | AR | NCM generator |
|---|---|---|
| Training, per block | 128 | 641 (1 prefix + levels 1..11 = 8+16+24+32+40+52+64+76+92+108+128 = 640) [claim:C-OURS-006] |
| Inference, trunk positions | 128 single-token steps, each attending to the cached prefix | 11 passes over 8+...+128 = 640 positions, plus the prefix |
| Sequential steps at inference | 128 | 11 generator passes + 1 tokenizer decoder pass |

At equal width and depth, an NCM training block therefore costs about 641/128 = 5.0 times an AR block in trunk FLOPs, and
inference does about five times the position-computations per sample. NCM's possible advantage is not total work but how few
sequential steps it needs: 11 against 128, which matters when latency at small batch is what counts and may not matter when
throughput at a saturating batch is. Both are hypotheses for M3 [claim:C-OURS-002], not findings. The paper's own accounting counts
padding and repeated exposure in its 28.8B positions [claim:C-NCM-007].

## What this implies for the comparison

- "Equal training positions" and "equal training samples" differ by 5x; the protocol must state which it uses. Report both.
- Parameter matching (decision D3) does not equalise compute: report FLOPs per sample alongside it.
- The AR arm must have a KV cache in `research/`, or the comparison flatters NCM.
- The tokenizer is a second training cost for NCM (36M parameters at paper scale, 30k updates at batch 4096 in the paper) that the AR arm
  does not pay; total cost includes it.

## Measured so far

On an Apple M4 (MPS, fp32), a 4M-parameter generator (dim 256, 4 layers) takes about 1.5 s for forward and backward at batch 64
(641 positions each) with or without the block-diagonal mask, so the mask costs nothing measurable. Throughput on this device
is not representative of CUDA and is recorded only to explain why the learning runs use batch 32.

Sizing probe (claim C-OURS-008, run `shared-learn-bench-s0-4568ad42`): one training step (forward, backward, AdamW) at batch 4 windows of
128 tokens, fp32, MPS, same block in both arms, AR against the NCM generator of the same width, depth and heads:

| width x layers | AR params | NCM gen params | AR step | NCM step | NCM/AR time | NCM/AR positions |
|---|---|---|---|---|---|---|
| 256 x 4 | 5.3M | 4.4M | 19 ms | 110 ms | 5.66 | 5.01 |
| 384 x 6 | 13.8M | 12.4M | 43 ms | 229 ms | 5.32 | 5.01 |
| 512 x 8 | 29.9M | 28.1M | 84 ms | 429 ms | 5.09 | 5.01 |
| 768 x 12 | 91.3M | 88.5M | 228 ms | 1076 ms | 4.72 | 5.01 |

The time ratio follows the position ratio and falls toward it as the model grows, so at these sizes the accounting is a good predictor of
cost; the excess at small sizes is fixed per-step overhead (kernel launches for eleven per-level heads). The frozen tokenizer's encode adds
35 to 50 ms per step, constant in width: at 256 x 4 that is a third of the step. In training it can be done once per window and cached
(corruption happens after it), so `research/` should cache codes. Memory held at the end of a step: NCM 1.1, 2.2, 3.4, 5.3 GB against AR 1.2, 1.2,
1.2, 2.3 GB; the small figures include the driver's own baseline and MPS has no peak counter, so read the memory column as indicative only.
At batch 8 the 88.5M generator ran out of memory under a 0.6 watermark on a 16 GB machine (failed run `shared-learn-bench-s0-c83f68e1`).

What it does not show: sampling cost, bf16 or compiled speed on CUDA, or anything about quality. One run, median of five steps, so the
small differences between neighbouring rows are not established.

