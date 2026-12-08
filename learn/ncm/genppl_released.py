"""Gen-PPL and entropy of the released TinyStories NCM under GPT-2-large, next to the real-text reference (calibration of our
scorer against the paper's Table 8: data 9.67 / H 3.96, NCM with 12 NFE 15.41 / H 3.98; claims C-NCM-008, C-OURS-007).

    python -m learn.ncm.genppl_released --ckpt-dir DIR --ref-dir GPT2_LARGE_DIR --device mps

Samples come from OUR sampler on the released weights (parity, C-OURS-001), 256 per seed, seeds 42 0 1 2 3 as in the released eval
config. Real text = the first 128 released-BPE tokens of validation stories, decoded: the same length as the samples.
"""
from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import torch

from ncmlab import runs

from ..common.genppl import gen_ppl, load_reference, unigram_entropy
from .parity_released import FILES, openings
from .released import EOS_ID, PAD_ID, ReleasedBPE, build_generator, build_tokenizer, load_pt, sha256


def ents(token_rows) -> float:
    """Mean per-sample unigram entropy over generator token ids, each sample cut at its first end-of-text token."""
    def clean_row(r):
        r = r[:r.index(EOS_ID)] if EOS_ID in r else r
        return [t for t in r if t != PAD_ID]
    return statistics.fmean(unigram_entropy(clean_row(r)) for r in token_rows)


@torch.no_grad()
def main() -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True, type=Path)
    ap.add_argument("--ref-dir", required=True, type=Path)
    ap.add_argument("--val", type=Path, default=next(Path("data/raw/data").glob("validation-*.parquet")))
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 0, 1, 2, 3])
    ap.add_argument("--samples", type=int, default=256)
    ap.add_argument("--gen-batch", type=int, default=64)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--ref-dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    ap.add_argument("--score-batch", type=int, default=16)
    ap.add_argument("--no-record", action="store_true")
    a = ap.parse_args()
    t0, dev = time.time(), a.device
    d = a.ckpt_dir
    bpe = ReleasedBPE(d / "bpe_vocab_8192.pickle", d / "bpe_merges_8192.pickle")
    tok = build_tokenizer(load_pt(d / "tokenizer.pt")).to(dev)
    gen = build_generator(load_pt(d / "generator.pt"), tok).to(dev)
    rtok, rlm = load_reference(a.ref_dir, dev, getattr(torch, a.ref_dtype))
    m: dict = {"reference_model": "openai-community/gpt2-large", "reference_sha256": sha256(a.ref_dir / "model.safetensors"),
               "samples_per_seed": a.samples, "seeds": a.seeds, "ref_dtype": a.ref_dtype}

    real = openings(a.val, bpe, a.samples).tolist()
    r = gen_ppl([bpe.decode(x, cut_at_eos=False) for x in real], rtok, rlm, dev, batch_size=a.score_batch)
    m["real"] = {**r, "entropy": ents(real)}
    print(f"real text      Gen-PPL {r['gen_ppl']:.2f}  H {m['real']['entropy']:.3f}   (paper Data row: 9.67, 3.96)")

    per = []
    for seed in a.seeds:
        g = torch.Generator(device="cpu").manual_seed(seed)
        torch.manual_seed(seed)          # off-CPU the sampler uses the global stream (a CPU generator cannot drive a device tensor)
        rows = []
        for i in range(0, a.samples, a.gen_batch):
            n = min(a.gen_batch, a.samples - i)
            rows += gen.generate(tok, n, torch.full((n, 1), EOS_ID, dtype=torch.long, device=dev), generator=g if dev == "cpu" else None).cpu().tolist()
        s = gen_ppl([bpe.decode(x) for x in rows], rtok, rlm, dev, batch_size=a.score_batch)
        per.append({"seed": seed, **s, "entropy": ents(rows)})
        print(f"NCM seed {seed:>3}   Gen-PPL {s['gen_ppl']:.2f}  H {per[-1]['entropy']:.3f}   {(time.time()-t0)/60:.1f} min")
    m["per_seed"] = per
    ppls = [p["gen_ppl"] for p in per]
    m["mean_gen_ppl"], m["sd_gen_ppl"] = statistics.fmean(ppls), (statistics.stdev(ppls) if len(ppls) > 1 else 0.0)
    m["mean_entropy"] = statistics.fmean(p["entropy"] for p in per)
    print(f"NCM mean       Gen-PPL {m['mean_gen_ppl']:.2f} +/- {m['sd_gen_ppl']:.2f} (sd over {len(ppls)} seeds)  H {m['mean_entropy']:.3f}   (paper: 15.41, 3.98)")

    cfg = {"checkpoint_repo": "hazyresearch/ncm-checkpoints", "revision": "171e156fdf51d73e5013087e8eb45eb68c31fd39", "subdir": "tinystories",
           "block": "paper", "device": dev, "ref_dtype": a.ref_dtype, "gen_batch": a.gen_batch, "score_batch": a.score_batch, "seeds": a.seeds, "seeded_sampling": True, "samples": a.samples, "reference": "openai-community/gpt2-large@32b71b12",
           "ckpt_sha256": {f: sha256(d / f) for f in FILES}}
    rec = runs.new_run(arch="ncm", track="learn", stage="eval", seed=a.seeds[0], config=cfg, claims=["C-OURS-007"])
    final = runs.finish(rec, status="completed", metrics=m, note="Gen-PPL calibration of our scorer on the released TinyStories NCM")
    final["wall_seconds"] = time.time() - t0
    if not a.no_record:
        runs.append(final, Path("runs/runs.jsonl"))
    return m


if __name__ == "__main__":
    main()
