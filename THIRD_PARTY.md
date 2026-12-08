# Third-party material

No third-party code is copied verbatim. `learn/ncm/` and the `paper` block in `learn/common/blocks.py` were written by us from a reading of
the NCM release (and `learn/ar/` from a reading of minimind); where we follow their structure or parameter names closely (the `paper`
block, the quantizer's learned cascade, the tied distance head) we say so in the file header and keep the notices below. This file must be
updated in the same change that copies or adapts anything.

| Project | Licence | How we use it | Obligation |
|---|---|---|---|
| minimind (github.com/jingyaogong/minimind, commit 96de892) | Apache-2.0 | Reference for the pipeline stages and design. If we adapt code, keep the licence header, state changes, and list the file here. | Notice and change statement on adapted files |
| NCM (github.com/HazyResearch/ncm, commit 7250c427) | MIT, Copyright (c) 2025 hermann kumbong | Reference for the architecture. Parity tests load released checkpoints. If we adapt code (for example the multiscale quantizer), include the MIT notice. | Copyright and permission notice on adapted files |
| NCM released checkpoints (hazyresearch/ncm-checkpoints, revision 171e156f) | MIT (HF model metadata, 2026-12-08) | Parity check only: tinystories weights loaded read-only with weights_only=True, kept outside the repo, not redistributed | MIT notice if we ever redistribute weights or derivatives |
| minimind training data | various, partly distilled from hosted models | **Not used.** | n/a |
