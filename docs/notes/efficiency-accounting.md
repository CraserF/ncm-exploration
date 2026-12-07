# Efficiency accounting (derived, not measured)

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
