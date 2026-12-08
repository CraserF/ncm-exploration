# NCM: what it is, what is released, what we must build

Record, not prose. Sources: [@ncm-paper] (PDF-READ, partial), [@ncm-repo] (CODE-READ, partial), [@ncm-blog]. Read on
2026-12-06. Reading gaps are listed at the end; nothing below goes beyond what was read.

## The model in one page

Two stages. The first learns a hierarchy of discrete codes for a fixed-length text; the second learns to generate that
hierarchy from coarse to fine.

**Stage 1: multiscale residual VQ-VAE tokenizer.** Text x has L tokens. An encoder gives latents z in R^(L x d). For
levels k = 1..K, with code lengths l_1 < ... < l_K = L: downsample the current residual to l_k vectors, snap each to its
nearest entry in level k's codebook V_k (index r_k^i), map the chosen vectors back to length L with a reconstruction
operator R_k, add to the cumulative reconstruction z^(k) = z^(k-1) + R_k(e_k(r_k)), and the next residual is z minus
that sum. A small decoder maps the final z^ to token distributions at all L positions. Loss: token cross-entropy plus VQ
commitment and codebook MSE terms, straight-through gradients. **Nested dropout**: each training step keeps only the
first k levels for a sampled cutoff k and evaluates the losses there, which forces early levels to carry meaning.
[claim:C-NCM-004]

**Stage 2: generator.** Tokenizer frozen. A transformer receives, for every level k, the resized cumulative
reconstruction z~^(k-1) (projected to the hidden width) at l_k positions, all levels concatenated, and predicts the
codes r_k at every position. One forward pass trains all levels (teacher forcing on true codes, with a fraction of
conditioning codes replaced by random codes from the same codebook so the model survives its own errors). Loss
L = -sum_k w_k sum_i log p(r_k^i | z~^(k-1)), w_k proportional to l_k^(-alpha). [claim:C-NCM-003] In the unconditional
setting attention is block-diagonal (each level block sees itself, plus a 1-token prefix). For conditional tasks a
prefix-LM pattern lets the prompt attend to itself and every target block attend to prompt plus itself.

**Generation.** K sequential forward passes. In pass k, sample all l_k codes in parallel (independently, given the
reconstruction so far), update the reconstruction, continue; finally decode to tokens with argmax. [claim:C-NCM-005]
Early levels are short, so the first passes are cheap. TinyStories uses l = [1, 8, 16, 24, 32, 40, 52, 64, 76, 92, 108,
128], 641 code positions in total. [claim:C-NCM-009]

## TinyStories configuration we start from

| | Tokenizer | Generator |
|---|---|---|
| Parameters | 36.43M | 88.61M |
| Shape | L=128, K=12, V_k=4096, d=384, 0 encoder blocks, 1 decoder block, 6 heads | 12 blocks, width 768, 12 heads, RoPE base 1e5 |
| Training | 30,000 updates, batch 4,096, LR 5e-4 to 5e-5 | 50,000 updates, batch 2,048, LR 3e-4 to 3e-5 |

[claim:C-NCM-001] [claim:C-NCM-002]. Total about 125M parameters and about 28.8B training positions [claim:C-NCM-007],
so it is not minimind-sized. Our scaled-down variant needs a sizing probe (roadmap M2) and an explicit parameter-matching
rule (decision D3).

## What the repo releases and what it does not

Released at commit 7250c427: generation, evaluation, benchmarking, the VQ-VAE, the multiscale quantizer (EMA codebooks,
dead-code restart, k-means init, train-time fine-level dropout) and the generator class. **Not released: any training
script, the generator loss, the code-corruption routine, the data pipeline, tokenizer training.** [claim:C-NCM-006]
So the training recipe has to be rebuilt from the paper, and that is exactly the part the tutorial teaches. The released
checkpoints give us a parity target for the inference path (claim C-OURS-001): load them into our model and compare
logits on fixed codes.

## Things the paper leaves open (status after the second reading, 2026-12-07)

1. **Resolved enough to start.** Loss exponent: alpha is not critical (Gen. PPL flat for alpha up to 1), so use alpha = 0, the
   ELBO weighting [claim:C-NCM-011] [claim:C-NCM-010]. Attention: block-diagonal [claim:C-NCM-013]. Still open: the exact
   per-level corruption schedule behind the chosen mean rate of 0.50 [claim:C-NCM-012]; we ablate it at small scale.
2. Whether the manual TinyStories level schedule in the repo config is the one behind the paper's Table 6 run; the paper also
   ablates six schedules (linear, quadratic, square-root, logarithmic, exponential, cosine) at K = 12 and the repo's list is
   hand-set. Open.
3. **Resolved from the code (spec below).** The encoder is token + position embedding only; Down_k and R_k are area pooling and
   interpolation (level 0 has a learned stride cascade); Phi is a 0.5 blend with a 3-tap convolution. Still unknown: everything about
   training (below).
4. **Resolved: the ELBO** [claim:C-NCM-010]. The bound uses the tokenizer's deterministic hierarchy, so a generator log-ratio is a
   log-ratio of lower bounds on text likelihood up to each text's bound gap. DPO on code-hierarchy log-probs is therefore a
   principled proxy, not an arbitrary one. The gap is the open part.
5. **Data preparation for TinyStories at L = 128.** The paper's dataset table cites FMLM+ [49] for it and uses a custom BPE; stories
   are cut at 128 tokens (samples end mid-sentence). Which TinyStories version and how stories are chunked or truncated is not in
   the text we read; the reference list is unread. Our AR arm must train on the same 128-token windows for a fair comparison.
6. Variable length and end-of-text: all runs are fixed-L. Handling for SFT and tool calls is ours to design.

## Implementation spec from the released code (second reading, 2026-12-07)

Verified by us against the code: [claim:C-NCM-016], [claim:C-NCM-017], [claim:C-NCM-018]; parameter totals reproduce the paper
[claim:C-NCM-019]. Points a re-implementer would get wrong:

- The paper says K = 12 levels and K generation steps; the generator only models levels 2 to 12, so inference is **11 passes** plus a
  unigram draw for the single level-0 code. The paper's NFE comparisons should be read with that in mind.
- The tokenizer's straight-through estimator exists at level 0 only; codebooks get no gradient (EMA); the commitment loss uses the
  cumulative reconstruction at every level.
- The repo's fine-level dropout differs from the paper's wording: the decoder sees a truncated reconstruction while the VQ terms use the
  full hierarchy, and the full 12 levels are never shown to the decoder in a dropped step. We implement the paper's version and the
  repo's version as an ablation (exploratory).
- The decoder has no positional encoding; the encoder's learned position embedding is the only place position enters. The pre-quantiser
  GroupNorm mixes statistics across positions including padding (subagent report, unverified).
- RoPE positions restart at 0 in each level block; attention is block-diagonal with a one-token prefix visible to all levels; head
  dimension 64, GELU 4x MLP, LayerNorm (not RMSNorm), QK-norm, biases on. Decision 2026-12-07: our NCM arm uses the AR arm's modern block
  instead (shared code, `learn/common/blocks.py`); the paper block is kept only to load the released checkpoint for the parity check.
  Design choices that follow, none verified against any source and all open for ablation: the encoder keeps its learned position
  embedding (it has no attention, so position must enter there), the tokenizer decoder block gets RoPE instead of no positional
  encoding, the generator's tied head and level embeddings are unchanged.
- Unknown (no training code): tokenizer reconstruction-loss details and padding handling, optimiser details beyond the paper's tables,
  how the generator's training prefix and the level-0 unigram are built, which positions the cross-entropy ignores.

## What this means for the post-training stages (design hypotheses, not findings)

| Stage | NCM difference to handle |
|---|---|
| SFT | Use conditional mode: prompt is the prefix, the answer is tokenised into codes, loss on answer codes only. The tokenizer must be trained on answer text, and answers must fit a fixed L. |
| LoRA | On the generator only; tokenizer stays frozen. Easy. |
| Distillation | Teacher and student have different output spaces (tokens vs codes), so logit matching does not transfer. Options: sequence-level (teacher text into the student's data), hidden-state or coarse-level alignment, and matching the tokenizer decoder's per-position token distributions to the teacher's. To be designed in M6. |
| DPO | Log-prob of a code hierarchy is exactly computable in one teacher-forced pass, but a text maps to many possible hierarchies, so it is a proxy for text likelihood. Read Appendix A first. |
| GRPO / RL | A sample costs K cheap passes. The policy is a product over K x l_k independent parallel choices (641 per sample, against about 128 for an AR story), so credit assignment and KL control differ. |
| Tool use | Tool calls need exact strings (names, arguments). The paper's own probes show coarse levels drop names (Appendix H, not read by us; the earlier research/experiment notes record it). Fixed L limits call length. |

## Reading gaps

Not read: figures; Tables 2, 3 and 8 numbers; Appendix A (ELBO), F.2 (transformer ablations), F.4 (sampling), G, H, J.
Subagent-only (unchecked): details of `next_concept.py`, `vqvae.py` and the generation configs beyond the TinyStories
YAML. Update the `coverage` field in `refs/sources.yaml` as these get read.

## Released TinyStories checkpoint, as loaded (2026-12-08)

config.yaml: generator 12 layers, 12 heads, width 768, biases, no dropout, `prefix_len` 1 with a raw-token prefix (the end-of-text token embedded by the
tokenizer's own embedding table, no position), rotary base 100000, QK-norm, level embedding, block-diagonal mask, heads tied to the codebooks with a learned
scale, `predict_level0: false` (level 0 comes from a stored unigram over 4096 codes, 3237 of them non-zero). `context_length: 129` in the config is not the
sequence length the weights use (the stored mask is 641 x 641). Tokenizer: 12 levels, 4096 codes, d = 384, learned stride cascade at level 0 only, one
bidirectional decoder block of 6 heads with no rotary or learned positions, `n_layers: 6` there means heads. Sampling defaults: temperature 1, no top-k, no
top-p. Special tokens: end-of-text id 0, pad id 1. All of this is verified by loading the weights into our code (claim C-OURS-001).
