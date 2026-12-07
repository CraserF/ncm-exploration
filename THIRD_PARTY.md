# Third-party material

Nothing is copied yet (milestone M0 has no model code). This file must be updated in the same change that copies or adapts
anything.

| Project | Licence | How we use it | Obligation |
|---|---|---|---|
| minimind (github.com/jingyaogong/minimind, commit 96de892) | Apache-2.0 | Reference for the pipeline stages and design. If we adapt code, keep the licence header, state changes, and list the file here. | Notice and change statement on adapted files |
| NCM (github.com/HazyResearch/ncm, commit 7250c427) | MIT (copyright holder named in its LICENSE) | Reference for the architecture. Parity tests load released checkpoints. If we adapt code (for example the multiscale quantizer), include the MIT notice. | Copyright and permission notice on adapted files |
| NCM released checkpoints (hazyresearch/ncm-checkpoints) | not checked | Parity check only, weights loaded read-only | Check the model card licence before redistributing anything derived |
| minimind training data | various, partly distilled from hosted models | **Not used.** | n/a |
