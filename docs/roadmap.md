# Roadmap

Status 2026-12-08: M0 and M1 done locally (M1 not yet run on Colab). M2 built: shared modern block, NCM tokenizer and generator (learn) train end to end on small runs, and the paper-block parity check against the released checkpoint passes behaviourally (C-OURS-001). The Gen-PPL scorer is built and calibrated on the released checkpoint (C-OURS-007: NCM row 15.27 against the paper's 15.41; Data row not reproduced). The cost half of the sizing probe is done (C-OURS-008: an NCM step costs 4.7 to 5.7 times an AR step of the same width, for 5.01 times the positions). Next: run `notebooks/03_sizing_probe.ipynb` on Colab to get GPU throughput (bf16, batch sweep), then choose run sizes; still to do for M2: the loss-against-size half of the probe, longer tokenizer and generator runs. Everything after is a plan; scope and order were agreed with the user (decisions.md).

## The shape of the work

Each model, autoregressive (AR) and NCM, is built twice. The `learn/` version is short and readable, one idea per file,
tied to a tutorial chapter and a Colab notebook. The `research/` version is fast (bf16, packed batches, compile, resumable,
run records) and is the one experiments use. A parity test per component keeps the two numerically equal on small
inputs, so the tutorial describes the code that produced the results.

## Milestones

| M | Deliverable | Done when |
|---|---|---|
| M0 | Repo, harness (sources, claims, run records, lint, llms.txt, BibTeX), notes, tutorial outline | Tests and `ncmlab.cli check` pass. **Done 2026-12-07** |
| M1 | AR arm, `learn/`: BPE tokenizer, TinyStories data, minimind-style decoder, pretraining, evaluation, chapters 1-5 with Colab notebooks | A small AR model trains end to end and writes a run record. **Done locally 2026-12-07** (5M params, 82 s on M4, val ppl 20.4, bit-exact resume tested). **Still to do: run `notebooks/01_ar_pretrain.ipynb` on Colab Pro and record the run** |
| M2 | NCM arm, `learn/`: multiscale VQ tokenizer (nested dropout, EMA codebooks), generator on the shared modern block (`learn/common/blocks.py`; paper-block variant only for parity), level-weighted loss, code corruption, K-pass generation, gen-PPL and entropy eval; parity check of the NCM mechanics against the released TinyStories checkpoint using the paper block | Our inference path matches the released checkpoint's logits within tolerance (claim C-OURS-001); small NCM trains and generates |
| M3 | `research/` versions of both arms with parity tests; speed benchmark (NFE and wall-clock) | Parity tests pass; throughput table recorded |
| M4 | SFT on both arms (instruction-style TinyStories data, licence checked) | Both arms follow the prompt format; constraint-satisfaction eval recorded |
| M5 | LoRA on both arms | Adapter runs recorded with trainable-parameter counts |
| M6 | Cross-architecture distillation (novelty) | Designs written first (comparison-protocol.md), then runs |
| M7 | DPO proxy and GRPO with verifiable rewards on both arms | Reward curves per sample and per wall-clock second |
| M8 | Tool-use training and exact-string evaluation (novelty); tool-use literature scan | Exact-match argument accuracy by level resolution |
| M9 | Write-up and reproduction package | Claims ledger has no `pending-run`; a stranger can rerun with one notebook per stage |

M1 and M2 can overlap: the AR arm is the template that makes the NCM code easier to read.

## Risks, in order of how much they could change the plan

1. **No released training code for NCM** [claim:C-NCM-006]. We rebuild the loss, corruption and data path from the paper;
   alpha and corruption rates are underspecified (notes/ncm-paper.md, open items 1-3). The parity check bounds the risk for
   inference, not for training. Mitigation: ablate alpha and corruption at small scale, record as exploratory.
2. **Compute.** The paper's TinyStories recipe is about 125M parameters and 28.8B positions [claim:C-NCM-007]. A Colab Pro
   budget cannot repeat that. Mitigation: a sizing probe in M2 (step time, memory, loss vs positions at 3-4 sizes) before
   fixing the run size, with the size as a config knob.
3. **Fixed length.** NCM tokenises fixed-length blocks; SFT answers and tool calls vary in length. Mitigation: pick L per
   task, measure truncation rates, and report them.
4. **Fair comparison.** AR has exact likelihood; NCM does not. We compare on generation quality, diversity and cost
   (comparison-protocol.md), not on perplexity.
5. **Block change vs paper.** A modern block cannot load the released weights, so parity covers mechanics only, and our results describe a modified NCM. Mitigation: paper-block ablation, said plainly in the write-up.
6. **Unverified literature.** Twelve sources are UNVERIFIED (refs report). Each must be read before it supports a claim.

## Open decisions for the user

| # | Decision | Recommendation |
|---|---|---|
| D1 | Licence for our code | Apache-2.0 (compatible with minimind and MIT NCM material, includes a patent grant) |
| D2 | SFT/DPO/RL data: which English open datasets | Decide at M4 after a licence and provenance check; candidates must not be distilled from hosted models without approval |
| D3 | Parameter-matching rule between AR and NCM | Report three: total including tokenizer, generator only, equal inference FLOPs per sample. Headline = total |
| D4 | Pre-registration: lock the comparison protocol before M4 results | Lock after M3 parity, before any SFT result |
| D5 | Experiment tracker: our JSONL run records only, or also wandb | JSONL is the record; wandb optional for live curves |
