# Decisions

Date, decision, alternatives, reason, who decided. Newest last.

| Date | Decision | Alternatives | Reason | Decided by |
|---|---|---|---|---|
| 2026-12-06 | New standalone repo in `ncm/`; research/experiment stays untouched | Add a track inside research/experiment | That repo is protocol-locked and Mac/MPS; this one is CUDA/Colab and meant to be reproduced by others | User |
| 2026-12-06 | Reference index = machine-readable source registry + claims ledger + generated llms.txt and BibTeX | RAG over papers; extend markdown ledger | Needed for publication traceability; no hosted tools see unpublished work | User |
| 2026-12-06 | Compute: Colab Pro; model size around minimind (64M-class); minimind is the pipeline template, research/experiment is the research-style template | T4-only sizing | User has Pro; minimind shows the full pipeline downsized | User |
| 2026-12-07 | Novelty = fine-tuning, cross-architecture distillation, tool-use training for NCM; shrink NCM slightly to fit | Reproduce NCM's own claims first | NCM post-training is unexplored; paper claims are tracked but not the goal | User |
| 2026-12-07 | Tutorial = numbered chapters + Colab notebooks, AR path first then NCM; stages as in docs/notes/minimind.md | Markdown only | Hands-on learning | User |
| 2026-12-07 | Milestone 1 = tokenizer, pretrain, SFT on both arms; LoRA, distillation, DPO, GRPO, tool use later | Everything at once | Open RL/DPO questions need a working base | User |
| 2026-12-07 | Two implementations per model: `learn/` (readable) and `research/` (efficient), with parity tests | One implementation | Tutorial must stay truthful about the code used for experiments | User |
| 2026-12-07 | Starting domain TinyStories; broaden toward minimind-style general data later | Broad data from the start | Comparable with the NCM paper; verifiable rewards are easy | User |
| 2026-12-07 | No Co-Authored-By trailer on commits here | Add trailer | Same as research/experiment | User |
| 2026-12-07 | `research/` = the efficient version: proper techniques, run for real results; `learn/` = simplified for teaching and notebooks | Single code path | User's definition of "efficient standalone" | User |
| 2026-12-07 | D1: code licence Apache-2.0 | MIT; undecided | Compatible with minimind (Apache-2.0) and NCM (MIT); patent grant | User (accepted recommendation) |
| 2026-12-07 | D3: parameter matching reported three ways (total incl. tokenizer = headline; generator-only; inference FLOPs per sample) | Single rule | No single rule is fair across AR and NCM | User (accepted recommendation) |
| 2026-12-07 | D4: lock the comparison protocol after M3 parity, before any SFT result | Lock now; never lock | Needs working code to pin details; must precede results that could bias it | User (accepted recommendation) |
| 2026-12-07 | Proceed with M1 and the research (NCM appendices, dataset licences, minimind trainers) | Wait | User instruction | User |
| 2026-12-07 | NCM arm uses the same modern block as the AR arm (RMSNorm, SwiGLU, GQA, per-head QK-norm, RoPE, no biases), implemented once in `learn/common/blocks.py`; applies to the generator and the tokenizer's decoder block. The released paper block (LayerNorm, GELU 4x, full MHA, biases) is kept only as a `paper` block variant for the parity check against the released checkpoint | Paper block for the NCM arm | The comparison should isolate the generation scheme (parallel coarse-to-fine vs next token), not 2017-style vs 2025-style blocks; also matches the direction of the fine-tuning work (LoRA, distillation) | User |
| 2026-12-07 | Consequence of the above: results are for "NCM with a modern block", not for the paper's exact model. Mitigation: exploratory ablation `paper` vs `modern` block at small scale; parity test covers the NCM mechanics (levels, input construction, tied head, masks) with the paper block | Claim parity for the modern variant | A different block cannot load the released weights, so inference parity can only be tested with the paper block | Assistant (flagged for user) |

