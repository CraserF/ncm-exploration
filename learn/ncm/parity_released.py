"""Parity check of our NCM inference mechanics against the released TinyStories checkpoint (claim C-OURS-001).

    python -m learn.ncm.parity_released --ckpt-dir /path/to/ncm-ckpt/tinystories

What it checks, in order of how hard each is to pass by accident:
  1. Buffers: our block-diagonal mask and level ids equal the ones stored in the released generator checkpoint, exactly.
  2. Tokenizer: encoding real TinyStories validation openings with OUR quantizer and decoding with OUR decoder reproduces the
     tokens (accuracy by number of levels used). A wrong resampling mode, cascade order or Phi form would break this.
  3. Generator, teacher-forced: per-level code accuracy and cross-entropy on the true codes. A wrong mask, rotary base or head
     would show here.
  4. Generation: samples drawn with our K-pass loop, decoded to text, printed for reading. Coherent English means the whole
     path (unigram level 0, 11 passes, decoder) works. Reading the text is a human judgement; it is not a metric.
The released code was read, not run. No reference logits exist on this machine, so this is behavioural parity, not numerical.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from ncmlab import runs

from ..common.data import clean, read_texts
from .generator import block_diagonal_mask
from .released import EOS_ID, LEVELS, ReleasedBPE, build_generator, build_tokenizer, load_pt, sha256

FILES = ["config.yaml", "tokenizer.pt", "generator.pt", "bpe_vocab_8192.pickle", "bpe_merges_8192.pickle"]


def openings(val_parquet: Path, bpe: ReleasedBPE, n: int, seq_len: int = 128) -> torch.Tensor:
    out = []
    for text in read_texts([val_parquet]):
        ids = bpe.encode(clean(text))
        if len(ids) >= seq_len:
            out.append(ids[:seq_len])
        if len(out) == n:
            break
    return torch.tensor(out)


@torch.no_grad()
def main() -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True, type=Path)
    ap.add_argument("--val", type=Path, default=next(Path("data/raw/data").glob("validation-*.parquet")))
    ap.add_argument("--windows", type=int, default=128)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-record", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    d = a.ckpt_dir
    hashes = {f: sha256(d / f) for f in FILES}
    tok_ck, gen_ck = load_pt(d / "tokenizer.pt"), load_pt(d / "generator.pt")
    bpe = ReleasedBPE(d / "bpe_vocab_8192.pickle", d / "bpe_merges_8192.pickle")
    tok = build_tokenizer(tok_ck)
    gen = build_generator(gen_ck, tok)
    tok, gen = tok.to(a.device), gen.to(a.device)
    print(f"tokenizer {tok.num_params()/1e6:.2f}M (incl. frozen codebooks), generator {gen.num_params()/1e6:.2f}M")
    m: dict = {"file_sha256": hashes, "tokenizer_params": tok.num_params(), "generator_params": gen.num_params()}

    # 1. buffers
    ref_mask = gen_ck["model"]["attn_mask_for_masking"][0, 0] == 0
    ours = block_diagonal_mask(LEVELS, 1)
    m["mask_equal"] = bool(torch.equal(ref_mask, ours))
    m["level_ids_equal"] = bool(torch.equal(gen_ck["model"]["lvl_1L"][0], gen.level_ids.cpu()))
    print(f"1. mask equal: {m['mask_equal']}, level ids equal: {m['level_ids_equal']}")

    # 2. tokenizer on real text
    ids = openings(a.val, bpe, a.windows).to(a.device)
    idx = tok.encode(ids)
    acc = {}
    for upto in (1, 2, 6, 11, 12):
        acc[upto] = (tok.decode_indices(idx, upto) == ids).float().mean().item()
    m["recon_acc_by_levels"] = acc
    m["codes_used_frac_mean"] = sum(i.unique().numel() for i in idx) / (len(idx) * 4096)
    print(f"2. tokenizer reconstruction accuracy by levels used: " + ", ".join(f"{k}:{v:.3f}" for k, v in acc.items()))

    # 3. generator teacher-forced, true codes
    cond = tok.quant.generator_inputs(idx)
    prefix = tok.wte(torch.full((ids.size(0), 1), EOS_ID, dtype=torch.long, device=a.device))
    tgt = torch.cat(idx[1:], dim=1)
    logits, o = gen(prefix, cond, tgt)
    m["tf_code_acc_by_level"], m["tf_code_ce_by_level"] = o["per_level_acc"], o["per_level_ce"]
    print("3. teacher-forced code accuracy by level: " + " ".join(f"{x:.2f}" for x in o["per_level_acc"]))
    print("   teacher-forced code CE by level:       " + " ".join(f"{x:.2f}" for x in o["per_level_ce"]))

    # 4. samples
    g = torch.Generator(device="cpu").manual_seed(a.seed)
    torch.manual_seed(a.seed)            # off-CPU the sampler uses the global stream
    toks, codes = gen.generate(tok, a.samples, torch.full((a.samples, 1), EOS_ID, dtype=torch.long, device=a.device),
                               generator=g if a.device == "cpu" else None, return_codes=True)
    texts = [bpe.decode(t.tolist(), cut_at_eos=True) for t in toks.cpu()]
    m["samples"] = texts
    print("4. samples (temperature 1, no top-k, as the released generation config):")
    for i, t in enumerate(texts):
        print(f"--- sample {i}\n{t}")
    real = [bpe.decode(r.tolist(), cut_at_eos=False) for r in ids[:2].cpu()]
    print("--- for comparison, real openings:\n" + "\n---\n".join(real))

    cfg = {"checkpoint_repo": "hazyresearch/ncm-checkpoints", "revision": "171e156fdf51d73e5013087e8eb45eb68c31fd39",
           "subdir": "tinystories", "windows": a.windows, "samples": a.samples, "device": a.device, "seed": a.seed,
           "block": "paper", "val_file": a.val.name}
    rec = runs.new_run(arch="ncm", track="learn", stage="eval", seed=a.seed, config=cfg, claims=["C-OURS-001"])
    final = runs.finish(rec, status="completed", metrics=m, note="parity vs released TinyStories checkpoint; behavioural, not numerical")
    final["wall_seconds"] = time.time() - t0
    if not a.no_record:
        runs.append(final, Path("runs/runs.jsonl"))
    return m


if __name__ == "__main__":
    main()
