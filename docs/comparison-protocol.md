# Comparison protocol (DRAFT, not locked)

Status: draft written 2026-12-07 before any model exists. It becomes the pre-registration when the user locks it
(decision D4, after M3 parity). After locking, every change goes in `docs/deviations.md` first. Anything run before locking
is exploratory and labelled so.

## Question

When NCM [@ncm-paper] is put through the same pipeline as a small autoregressive LLM [@minimind-repo], how does each stage change
quality, diversity, cost and reliability relative to the autoregressive baseline, and where does NCM's structure (parallel
levels, fixed length, no exact likelihood) help or hurt?

## Arms

| Arm | Model | Notes |
|---|---|---|
| AR | minimind-style decoder, vocabulary shared with NCM's text tokenizer | Same BPE for both arms so text is tokenised identically |
| NCM | multiscale VQ tokenizer + generator | Scaled down from the paper's TinyStories recipe; scaling rule in D3. **Uses the same block code as the AR arm** (`learn/common/blocks.py`), unlike the paper's LayerNorm/GELU block, so the arms differ only in the generation scheme; the paper-block variant is an exploratory ablation |

Both run in `learn/` and `research/` form; **headline results use `research/` only**, `learn/` results are for teaching.

## Matching rules

Matched: **identical 128-token windows** (NCM's fixed target length truncates 94.3% of TinyStories stories [claim:C-OURS-003]; the AR arm must be trained and scored on the same windows, and AR on full stories reported separately as context), training data and order, number of full-length training positions (the paper's accounting counts padding and
repeated exposure [claim:C-NCM-007]), learning-rate tuning budget (same sweep size per arm), seeds, hardware, precision.
Reported three ways because no single rule is fair: total parameters (tokenizer + generator for NCM), generator-only
parameters, and inference FLOPs per sample.

## Measures, per stage

| Measure | Why | Caveat |
|---|---|---|
| Generative perplexity under a fixed reference LM and mean per-sample unigram entropy, together | The paper's metric [@ncm-paper]; entropy guards against collapse | Reference-model dependent; always report both and the reference |
| AR held-out NLL; NCM tokenizer reconstruction accuracy and per-level code loss | Component health | Not comparable across arms: NCM has no exact text likelihood |
| NFE and wall-clock per sample at fixed batch, same GPU class | NCM's claimed advantage [claim:C-NCM-008] | Measure on Colab hardware; record GPU type |
| Task scores per stage (SFT constraint satisfaction, tool-call exact match, reward) | Does the stage work? | Task suites defined before M4 |
| Efficiency, measured per sample on one GPU type: generator FLOPs (counted, not assumed), peak memory, samples/s and tokens/s at batch 1 and at the saturating batch, with the AR arm given a KV cache | The user's research aim is NCM's efficiency, and an AR arm without a cache would flatter NCM | NCM passes: 11 plus the tokenizer decoder, not 12; AR cost grows with sequence length, NCM's is fixed at L = 128 |
| Run cost: GPU seconds and Colab units | Total cost, including failed runs and tokenizer training | Units drift; record date |
| Seed failure rate | Small models fail unpredictably | At least 5 seeds near any decision threshold; never 3; failed and censored runs kept |

## Per-stage questions (hypotheses without a predicted direction)

1. Pretraining: where do AR and NCM sit on the quality/entropy-versus-NFE frontier at equal training positions?
2. SFT: does prefix-conditioned NCM learn the prompt format as reliably as AR, and at what answer length does fixed L bite?
3. LoRA: how many trainable parameters reach a given SFT score in each arm?
4. Cross-architecture distillation: which transfer routes (sequence-level, hidden-state, token-distribution) move
   information across the arm boundary, and at what cost against training the student directly?
5. DPO and GRPO: reward gained per generated sample and per wall-clock second; does NCM's cheap sampling convert into
   faster policy improvement, and does the product-of-parallel-codes policy destabilise training?
6. Tool use: exact-match accuracy of call arguments against the resolution of the level at which they are determined.

## Threats to validity (known now)

- Underspecified NCM training details (alpha, corruption schedule): our NCM may be weaker than the authors'. Mitigation: parity
  on inference, ablate on training, say so.
- Reference-model perplexity can be gamed by low-entropy samples. Mitigation: entropy reported with every number.
- Tuning asymmetry: AR has a well-trodden recipe, NCM does not. Mitigation: equal sweep budget, report the sweep.
- Single dataset (TinyStories) is narrow and synthetic. Mitigation: a second domain in M9 if budget allows.
- Colab hardware varies between sessions. Mitigation: record GPU per run, compare speed only within one GPU type.
