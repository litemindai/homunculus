# weeble-G1-Homunculus-x4

**Status: template card. The weights are not published in this repository.**

Base model: weeble G1 humanoid walking policy (MuJoCo Playground), https://github.com/mottopanikeiku/weeble

## Architecture change

Base MLP (swish) 224,954 params widened 4x to 2,865,722 (12.7x).

## Verification (measured)

- random observations, float32: logit gap 1.8e-6
- 12 episodes x 500 steps: 0 falls for both; tracking error 0.0482/0.1124/0.2725 original vs 0.0483/0.1126/0.2725 widened
- upstream WASM parity test (g1-walk) passes, max action error 2.6e-7
- Closed loop 10 s at 0.8 m/s in WASM MuJoCo: x=7.11 and height 0.742 for both
- Upstream weakness unchanged: poor turning, no get-up.

## What it is

A **wider** copy of the base model that computes **the same function**, produced by exact duplication-tiling (no data, no training, no gradient steps). It is not a new or more capable model. Do not evaluate it expecting better accuracy, and do not market it as a different model size with new abilities.

## Intended use

Research on widening and warm starts: someone who later wants to train at the wider size can start from a point whose function is verified to equal the base model. Caveat (follows from identical gradients; our short numerical check of it is unconfirmed and needs a re-run): without symmetry-breaking noise, the duplicated units receive identical gradients and stay exact copies, so the added capacity is dead until you break the symmetry (the Net2Net recipe). A short earlier experiment (not part of this repository's scope) showed no measurable gain from the added capacity.

## Known limits

Single seed, no training. Tiling preserves the function and adds no skill. The duplication rule is Net2WiderNet from Net2Net (Chen, Goodfellow, Shlens, 2015, https://arxiv.org/abs/1511.05641).

## License notice

Model names, trademarks and weights belong to their owners. This model is derived from weeble G1 humanoid walking policy, whose license applies: MIT for the weeble code; robot models BSD-3 (Menagerie); Playground/Brax Apache-2.0 (as listed by the upstream project). Check those terms (including rules on naming, attribution and redistribution of derivatives) before publishing anything derived. The name pattern `<base>-Homunculus-x<k>` is neutral and does not imply endorsement by the base model's owner. Commercial names are subject to their owners' licenses.
