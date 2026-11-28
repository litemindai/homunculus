# Falcon-H1-Tiny-90M-Instruct-Homunculus-inner-x2

**Status: template card. The weights are not published in this repository.**

Base model: tiiuae/Falcon-H1-Tiny-90M-Instruct, https://huggingface.co/tiiuae/Falcon-H1-Tiny-90M-Instruct

## Architecture change

91,131,072 params widened 2x on four inner axes (MLP hidden, attention heads with GQA, Mamba2 heads, Mamba d_state) to 165,459,840.

## Verification (measured)

- fp32 vs HF transformers: max logit diff 1.1e-4 (noise floor of the same model fp32 vs fp64 is 1.85e-4 on logits of scale about 55), argmax identical
- greedy generation, 15 prompts, 678 tokens: 15/15 token-identical
- 3 chat questions: token-identical to the original (3 of 3 questions for this model, results/qa_inner_k2.json; the x3 model is also 3 of 3)
- JS engine in the browser: widened vs original max logit diff 0.00e+00 (30/30 tokens)
- widen then shrink: 0 differing elements out of 91,131,072
- Not widened: attention head_dim (RoPE), layer count, vocabulary.

## What it is

A **wider** copy of the base model that computes **the same function**, produced by exact duplication-tiling (no data, no training, no gradient steps). It is not a new or more capable model. Do not evaluate it expecting better accuracy, and do not market it as a different model size with new abilities.

## Intended use

Research on widening and warm starts: someone who later wants to train at the wider size can start from a point whose function is verified to equal the base model. Caveat (follows from identical gradients; our short numerical check of it is unconfirmed and needs a re-run): without symmetry-breaking noise, the duplicated units receive identical gradients and stay exact copies, so the added capacity is dead until you break the symmetry (the Net2Net recipe). A short earlier experiment (not part of this repository's scope) showed no measurable gain from the added capacity.

## Known limits

Single seed, no training. Tiling preserves the function and adds no skill. The duplication rule is Net2WiderNet from Net2Net (Chen, Goodfellow, Shlens, 2015, https://arxiv.org/abs/1511.05641).

## License notice

Model names, trademarks and weights belong to their owners. This model is derived from tiiuae/Falcon-H1-Tiny-90M-Instruct, whose license applies: license 'other', falcon-llm-license, https://falconllm.tii.ae/falcon-terms-and-conditions.html (we have not reproduced its terms here). Check those terms (including rules on naming, attribution and redistribution of derivatives) before publishing anything derived. The name pattern `<base>-Homunculus-x<k>` is neutral and does not imply endorsement by the base model's owner. Commercial names are subject to their owners' licenses.
