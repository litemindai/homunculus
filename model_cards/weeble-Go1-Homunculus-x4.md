# weeble-Go1-Homunculus-x4

**Status: template card. The weights are not published in this repository.**

Base model: weeble Go1 walking policy (MuJoCo Playground), https://github.com/mottopanikeiku/weeble

## Architecture change

Base MLP 48-512-256-128-24 (192,408 params, swish) widened 4x to 48-2048-1024-512-24 (2,735,640 params, 14.2x).

## Verification (measured)

- random observations, float32: logit gap 6.7e-6
- 40 episodes x 500 steps in MuJoCo C: 0 falls for both; tracking error (fwd/lat/yaw) 0.0384/0.0386/0.0378 original vs 0.0385/0.0391/0.0375 widened
- upstream WASM parity test with the widened weights passes for go1-walk, go1-walk-push, go1-walk-rough, go1-getup; max action error 4.2e-7
- Long trajectories are chaotic: qpos gap passes 1e-3 after about 100 to 400 steps for some commands, as it also does for the original in float32 vs float64. Claim: same function, same behavior, not same trajectory.
- Widened policy costs about 16 ms per control step in JS (original 0.4 ms), above the 20 ms budget on slow devices.

## What it is

A **wider** copy of the base model that computes **the same function**, produced by exact duplication-tiling (no data, no training, no gradient steps). It is not a new or more capable model. Do not evaluate it expecting better accuracy, and do not market it as a different model size with new abilities.

## Intended use

Research on widening and warm starts: someone who later wants to train at the wider size can start from a point whose function is verified to equal the base model. Caveat (follows from identical gradients; our short numerical check of it is unconfirmed and needs a re-run): without symmetry-breaking noise, the duplicated units receive identical gradients and stay exact copies, so the added capacity is dead until you break the symmetry (the Net2Net recipe). A short earlier experiment (not part of this repository's scope) showed no measurable gain from the added capacity.

## Known limits

Single seed, no training. Tiling preserves the function and adds no skill. The duplication rule is Net2WiderNet from Net2Net (Chen, Goodfellow, Shlens, 2015, https://arxiv.org/abs/1511.05641).

## License notice

Model names, trademarks and weights belong to their owners. This model is derived from weeble Go1 walking policy, whose license applies: MIT for the weeble code; robot models BSD-3 (Menagerie); Playground/Brax Apache-2.0 (as listed by the upstream project). Check those terms (including rules on naming, attribution and redistribution of derivatives) before publishing anything derived. The name pattern `<base>-Homunculus-x<k>` is neutral and does not imply endorsement by the base model's owner. Commercial names are subject to their owners' licenses.
