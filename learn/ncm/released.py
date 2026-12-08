"""Load the released NCM TinyStories checkpoint into our code, for the parity check (claim C-OURS-001).

What this is for: the released inference-only checkpoint (hazyresearch/ncm-checkpoints, MIT) holds a tokenizer and a generator
trained with the paper's block. We rebuild both with `block="paper"` (learn/common/blocks.py), rename the state-dict keys, and run
OUR quantizer, masks, heads and sampling loop on the released weights. If our mechanics match the authors', the output is
coherent English; if one detail is wrong (a mask, a rotary base, a resampling mode), it is not. The released code was read
(CODE-READ), never run.

Safety: checkpoints load with torch.load(weights_only=True); the BPE files are pickles, read through an unpickler that
refuses every global (they hold only dicts, lists, tuples, ints and bytes; checked with pickletools first).
"""
from __future__ import annotations

import hashlib
import io
import pickle
from pathlib import Path

import regex
import torch

from .generator import GenConfig, NCMGenerator
from .vqvae import VQVAE, TokConfig

LEVELS = (1, 8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128)   # released TinyStories config
EOS_ID, PAD_ID = 0, 1                                        # released BPE vocabulary: <|endoftext|>, <|pad|>
PRETOK = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _DataOnly(pickle.Unpickler):
    def find_class(self, module, name):  # any global (a callable) is refused
        raise pickle.UnpicklingError(f"refusing global {module}.{name}")


def load_data_pickle(path: Path):
    return _DataOnly(io.BytesIO(Path(path).read_bytes())).load()


class ReleasedBPE:
    """Byte-level BPE with the released vocabulary and merges. Encoding: split with PRETOK, merge by earliest rule."""

    def __init__(self, vocab_path: Path, merges_path: Path):
        self.vocab: dict[int, bytes] = load_data_pickle(vocab_path)
        self.rank = {tuple(m): i for i, m in enumerate(load_data_pickle(merges_path))}
        self.ids = {b: i for i, b in self.vocab.items()}
        self._cache: dict[bytes, list[int]] = {}

    def _word(self, w: bytes) -> list[int]:
        if w in self._cache:
            return self._cache[w]
        parts = [bytes([b]) for b in w]
        while len(parts) > 1:
            pairs = [(self.rank.get((parts[i], parts[i + 1]), 1 << 60), i) for i in range(len(parts) - 1)]
            r, i = min(pairs)
            if r == 1 << 60:
                break
            parts[i:i + 2] = [parts[i] + parts[i + 1]]
        out = self._cache[w] = [self.ids[p] for p in parts]
        return out

    def encode(self, text: str) -> list[int]:
        return [t for w in regex.findall(PRETOK, text) for t in self._word(w.encode("utf-8"))]

    def decode(self, ids, cut_at_eos: bool = True) -> str:
        ids = list(ids)
        if cut_at_eos and EOS_ID in ids:
            ids = ids[:ids.index(EOS_ID)]
        return b"".join(self.vocab[i] for i in ids if i not in (EOS_ID, PAD_ID)).decode("utf-8", errors="replace")


def load_pt(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def tokenizer_config() -> TokConfig:
    return TokConfig(vocab_size=8192, seq_len=128, levels=LEVELS, codebook=4096, dim=384, dec_layers=1, heads=6, kv_heads=6,
                     ffn_mult=4.0, norm_eps=1e-6, dropout=0.0, ema_decay=0.95, phi_ratio=0.5, fine_drop_prob=0.0, block="paper")


def generator_config() -> GenConfig:
    return GenConfig(levels=LEVELS, codebook=4096, tok_dim=384, dim=768, layers=12, heads=12, kv_heads=12, prefix_len=1,
                     ffn_mult=4.0, rope_theta=1e5, norm_eps=1e-6, block="paper")


def rename_tokenizer(sd: dict) -> dict:
    """Released tokenizer keys -> ours. EMA statistics (ema_*, codebook_hit_*) are training state and are dropped."""
    out = {}
    for k, v in sd.items():
        if k.startswith("vq.ema_") or k.startswith("vq.codebook_hit_"):
            continue
        if k.startswith("encoder."):
            nk = k[len("encoder."):]                                   # wte.weight, wpe.weight
        elif k.startswith("vq.embeddings."):
            nk = f"quant.codebooks.{k.split('.')[2]}"                  # a bare Parameter in a ParameterList
        elif k.startswith("vq.quant_resi."):
            _, _, i, tail = k.split(".", 3)
            nk = f"quant.phi.{i}.conv.{tail}"
        elif k.startswith("vq.learned_down_l1."):
            nk = "quant.down0.convs." + k[len("vq.learned_down_l1."):]
        elif k.startswith("vq.learned_up_l1."):
            nk = "quant.up0.convs." + k[len("vq.learned_up_l1."):]
        elif k.startswith("decoder.middle_block."):
            nk = "dec_blocks.0." + k[len("decoder.middle_block."):]
        elif k == "decoder.ln_f.weight":
            nk = "dec_norm.weight"
        elif k == "decoder.output_layer.weight":
            nk = "out.weight"
        else:
            raise KeyError(f"unmapped tokenizer key {k}")
        out[nk] = v
    return out


def rename_generator(sd: dict) -> dict:
    out = {}
    for k, v in sd.items():
        if k in ("lvl_1L", "attn_mask_for_masking"):
            continue                                                   # buffers: compared with ours in the parity script
        if k.startswith("transformer.blocks."):
            nk = "blocks." + k[len("transformer.blocks."):]
        elif k.startswith("transformer.wte."):
            nk = "wte." + k[len("transformer.wte."):]
        elif k == "transformer.wle.weight":
            nk = "wle.weight"
        elif k.startswith("transformer.ln_f."):
            nk = "norm." + k[len("transformer.ln_f."):]
        elif k.startswith("lm_heads.") and k.endswith(".proj.weight"):
            nk = f"proj.{k.split('.')[1]}.weight"
        elif k.startswith("lm_heads.") and k.endswith(".log_inv_T"):
            continue                                                   # gathered into one vector below
        else:
            raise KeyError(f"unmapped generator key {k}")
        out[nk] = v
    out["log_inv_T"] = torch.stack([sd[f"lm_heads.{j}.log_inv_T"] for j in range(len(LEVELS) - 1)])
    return out


def build_tokenizer(ckpt: dict) -> VQVAE:
    tok = VQVAE(tokenizer_config())
    sd = rename_tokenizer(ckpt["model"])
    own = tok.state_dict()
    codebooks = {k: sd.pop(k) for k in list(sd) if k.startswith("quant.codebooks.")}
    missing, unexpected = tok.load_state_dict(sd, strict=False)
    stray = [m for m in missing if not (m.startswith("quant.ema_") or m.startswith("quant.codebooks."))]
    if stray or unexpected:
        raise RuntimeError(f"tokenizer load mismatch: missing {stray}, unexpected {unexpected}")
    for k, v in codebooks.items():
        i = int(k.rsplit(".", 1)[1])
        tok.quant.codebooks[i].data.copy_(v)
    assert all(own[k].shape == v.shape for k, v in sd.items())
    return tok.eval()


def build_generator(ckpt: dict, tok: VQVAE) -> NCMGenerator:
    c = generator_config()
    gen = NCMGenerator(c, [tok.quant.codebooks[k].data for k in range(1, c.K)])
    sd = rename_generator(ckpt["model"])
    missing, unexpected = gen.load_state_dict(sd, strict=False)
    stray = [m for m in missing if m != "level0_counts"]
    if stray or unexpected:
        raise RuntimeError(f"generator load mismatch: missing {stray}, unexpected {unexpected}")
    gen.level0_counts.copy_(ckpt["inference"]["level0_unigram"])      # a probability vector; only its ratios are used
    return gen.eval()
