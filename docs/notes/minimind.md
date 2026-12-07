# minimind: the pipeline template

Record. Source: [@minimind-repo] (CODE-READ, partial; commit 96de892). Read 2026-12-06.

## What it is

A tiny-LLM teaching project: a Qwen3-style decoder (RMSNorm, SwiGLU, RoPE with base 1e6, QK-norm, grouped-query attention,
tied embeddings, optional MoE) at 64M parameters, 6,400-token vocabulary, and a trainer for every post-training stage,
written without framework wrappers. [claim:C-MM-001] The point is that you can read all of it and run it cheaply: its
README reports roughly two hours on one consumer GPU for pretraining plus SFT [claim:C-MM-002].

## Stage ladder, files, and the NCM counterpart

| # | Stage | minimind file | Core idea to teach | NCM version (to build) | Read by us |
|---|---|---|---|---|---|
| 1 | Tokenizer | `trainer/train_tokenizer.py` | BPE; small vocab keeps embeddings from dominating a tiny model | BPE plus the multiscale VQ tokenizer | no |
| 2 | Pretrain | `trainer/train_pretrain.py`, `PretrainDataset` | next-token loss on every non-pad token, warmup-free cosine LR, accumulation, bf16, resume | generator on codes, level-weighted loss, code corruption | yes |
| 3 | Full SFT | `trainer/train_full_sft.py`, `SFTDataset` | chat template; loss only on assistant spans (label mask) [claim:C-MM-004] | prefix-conditioned generation, loss on answer codes | dataset class only |
| 4 | LoRA | `trainer/train_lora.py`, `model/model_lora.py` | low-rank adapters on linear layers | adapters on the generator | no |
| 5 | Distillation | `trainer/train_distillation.py` | student matches a teacher | cross-architecture (AR to NCM and back) | no |
| 6 | DPO | `trainer/train_dpo.py` | preference pairs, frozen reference model [claim:C-MM-005] | likelihood proxy over code hierarchies | loss only |
| 7 | PPO, GRPO, CISPO | `trainer/train_ppo.py`, `train_grpo.py`, `rollout_engine.py` | on-policy rollouts, reward, group-relative advantage | cheap K-pass rollouts | no |
| 8 | Tool use, agentic RL | `trainer/train_agent.py`, `scripts/eval_toolcall.py` | structured calls in chat template | exact-string behaviour under coarse-to-fine | no |
| 9 | Eval, serve, export | `eval_llm.py`, `scripts/*` | benchmark harness, API, conversion | gen-PPL, entropy, NFE and wall-clock | no |

All stages exist in the repo [claim:C-MM-003]. The "Read by us" column says what the notes above rest on; the rest is from
the file listing and README only.

## Things to copy in spirit and things to avoid

- Copy in spirit: one script per stage, flags for everything, resume from checkpoint, tiny enough to read, and cost tables
  so a learner knows what a run costs.
- Avoid: its data (Chinese-heavy, partly distilled from hosted models, see THIRD_PARTY.md); its fused stage scripts that
  hide the label mask; no run records and no seeds. We add those.
- Sizing note: the README relays MobileLLM's finding that depth beats width for sub-billion models and says d_model below
  512 hurts [@mobilellm-paper] (relayed claim, unverified). Do not rely on it until the paper is read.
