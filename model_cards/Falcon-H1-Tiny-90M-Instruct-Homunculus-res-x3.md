# Falcon-H1-Tiny-90M-Instruct-Homunculus-res-x3

**Status: template card. The weights are not published in this repository.**

Base model: tiiuae/Falcon-H1-Tiny-90M-Instruct, https://huggingface.co/tiiuae/Falcon-H1-Tiny-90M-Instruct

## Architecture change

91,131,072 params widened 3x on the residual stream (d_model 512 to 1536; every coordinate duplicated, RMSNorm unchanged, tied lm_head fixed by lm_head_multiplier/3) to 273,174,720.

## Verification (measured)

- fp32 vs HF transformers: max logit diff 2.1e-4 (fp32 noise floor 1.85e-4), argmax identical
- greedy generation: 15/15 token-identical
- 3 chat questions: token-identical to the original
- Round-trip (widen then shrink) was run for the residual stream at k=2 only (0 differing elements), not k=3
- Needs about 1.5 GB RAM in fp32 together with the original.

## What it is

A **wider** copy of the base model that computes **the same function**, produced by exact duplication-tiling (no data, no training, no gradient steps). It is not a new or more capable model. Do not evaluate it expecting better accuracy, and do not market it as a different model size with new abilities.

## Intended use

Research on widening and warm starts: someone who later wants to train at the wider size can start from a point whose function is verified to equal the base model. Caveat (follows from identical gradients; our short numerical check of it is unconfirmed and needs a re-run): without symmetry-breaking noise, the duplicated units receive identical gradients and stay exact copies, so the added capacity is dead until you break the symmetry (the Net2Net recipe). A short earlier experiment (not part of this repository's scope) showed no measurable gain from the added capacity.

## Known limits

Single seed, no training. Tiling preserves the function and adds no skill. The duplication rule is Net2WiderNet from Net2Net (Chen, Goodfellow, Shlens, 2015, https://arxiv.org/abs/1511.05641).

## License notice

Model names, trademarks and weights belong to their owners. This model is derived from tiiuae/Falcon-H1-Tiny-90M-Instruct, whose license applies: license 'other', falcon-llm-license, https://falconllm.tii.ae/falcon-terms-and-conditions.html (we have not reproduced its terms here). Check those terms (including rules on naming, attribution and redistribution of derivatives) before publishing anything derived. The name pattern `<base>-Homunculus-x<k>` is neutral and does not imply endorsement by the base model's owner. Commercial names are subject to their owners' licenses.
