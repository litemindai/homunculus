# Neural Inheritance: Weight Inheritance as a Training-Free Propagation Transform

![Homunculus family](../cover.jpg)

*The original small fly gives the giant fly the jewel of knowledge: the small one taught the large one without training, and the reverse holds inside the family.*

> Status: internal lab report, 28 November 2026. Single seed, no training of any kind. Evidence level: the Falcon and numpy results in other papers are backed by raw files in `results/`. For this paper, the raw files of the LunarLander and weeble runs were lost in a sandbox reset, so the behavioral numbers below come from our earlier run logs and were not re-run in the audit. What the audit did re-check is marked "re-verified".

## Abstract

We define "neural inheritance" as a direct transform of a trained network's weights that produces a wider network (more parameters) computing **exactly the same function**, with no training, no data and no recording. The rule is duplication-tiling: copy every unit k times and divide the next layer's weights by k. We applied the rule to real embodied control policies: LunarLander (4,996 to 69,124 parameters), and the weeble policies for the Go1 dog (192,408 to 2,735,640) and the G1 humanoid (224,954 to 2,865,722). Result: the function matches up to floating-point noise (logit difference between 5.3e-15 in float64 and 6.7e-6 in float32), and 0 of 1000 landing episodes differ between the original and the widened policy. We also document an important negative: long walking trajectories do not match frame by frame even between the original in float32 and the original in float64, so we claim "same function and same behavior", not "same trajectory".

## 1. Introduction

The idea: instead of training a larger model from scratch, start from a small trained model and expand it with a mathematical transform that does not change its function. The transform adds no new skill. It adds **room** that a later training stage could use (outside the scope of this report). The goal here is to verify that the transform itself is exact on embodied policies that can be watched live.

## 2. Method

For an MLP policy with layers `W1 (h1 x d)`, `W2 (h2 x h1)`, ..., `Wn (a x h_(n-1))` and elementwise activations (tanh or swish):

1. First layer: copy the rows of `W1` and the bias terms k times.
2. Middle layers: copy the rows k times and copy the columns k times, dividing the columns by k.
3. Last layer: copy the columns k times and divide them by k.
4. Any input normalizer stays unchanged.

Argument: each copy of a unit computes the same activation a, and the sum of k copies multiplied by w/k returns w*a. The activation is elementwise, so duplication does not affect it.

Tools: numpy and Python for verification, Gymnasium (Box2D) and MuJoCo 3.17 (C) as references, and JavaScript (box2d-wasm and MuJoCo WASM) for live runs in the browser.

## 3. Results

### 3.1 LunarLander (sb3/ppo-LunarLander-v2)

Original: actor network 8 -> 64 tanh -> 64 tanh -> 4, 4,996 parameters. Widened k=4: hidden 256, 69,124 parameters (13.8x). Re-verified in the audit: both parameter counts, computed from the real sb3 `policy.pth` actor (`code/widen_mlp_numpy.py`), and a logit gap of 1.6e-14 in float64 and 8.6e-6 in float32 with argmax identical on 20000 of 20000 random observations (our own random inputs, not the original run's inputs, so the exact values below differ but the order of magnitude is the same).

| Test | Result |
|---|---|
| 20,000 random observations, float64 | max logit diff 5.3e-15 |
| same inputs, float32 | max logit diff 1.9e-6, argmax identical 20000/20000 |
| real Gymnasium LunarLander-v3, 300 seeds (1000 to 1299) | mean return 244.05, success (>=200) 97.3%, 0 of 300 episodes differ, max return diff 0.0 |
| same environment, 1000 seeds (1000 to 1999) | success 96.4%, mean 243.8, 0 episodes differ |
| JS version of the environment (box2d-wasm), same 1000 seeds | success 94.9%, mean return 240.7, original = widened in every episode, max logit gap 1.4e-14 |
| headless Chrome with the delivered page, "1000 fast landings" button (seeds 777000 to 777999) | original 948/1000 and widened 948/1000 successes, 0 episodes differ, max logit gap 1.2e-14 |

Honest limits: (a) the model was trained on LunarLander-v2 and tested on v3 because v2 no longer exists; the original's result of 97.3% stays close to the 233.56 mean reward stated on its model card (https://huggingface.co/sb3/ppo-LunarLander-v2). (b) The JS version is not bit-identical with Gymnasium: the simulation is the same for the first 14 steps to 4 decimal places, then trajectories drift (median 15 steps to a 1e-3 difference) because Box2D 2.3 differs from 2.4, and the JS success rate is about 1.5 points lower (94.9% versus 96.4%). (c) The model card on Hugging Face states no license; it is attributed to sb3 and we claim no license.

### 3.2 weeble: Go1 dog and G1 humanoid (MuJoCo)

Source: https://github.com/mottopanikeiku/weeble (MIT). The policy is an MLP with swish activation. Widened k=4.

| Policy | Original | Widened | Ratio |
|---|---|---|---|
| Go1 | 48-512-256-128-24, 192,408 | 2048/1024/512, 2,735,640 | 14.2x |
| G1 | 224,954 | 2,865,722 | 12.7x |

Re-verified in the audit: the Go1 parameter counts follow from the architecture (192,408 and 2,735,640). The G1 architecture is not in this package, so its counts are not re-derived. Everything else in this section comes from earlier run logs; the sources and result files were lost in a sandbox reset, so it needs a re-run to be re-verified.

- Python with MuJoCo C 3.17, float32: logit gap on random observations 6.7e-6 (dog) and 1.8e-6 (G1), and about 1e-6 on the states the policy visits.
- Behavior (500 steps, random commands): dog, 40 episodes, 0 falls for the original and 0 for the widened policy. Tracking error (forward/lateral/yaw): original 0.0384/0.0386/0.0378 and widened 0.0385/0.0391/0.0375. G1, 12 episodes: 0 falls for both, 0.0482/0.1124/0.2725 versus 0.0483/0.1126/0.2725. Original float64 versus float32 gives a difference of the same size, so the differences are rounding noise.
- The project's official parity test (WASM versus MuJoCo C fixtures, 200 control steps, tolerance 1e-5) with the widened weights: passed for go1-walk, go1-walk-push, go1-walk-rough, go1-getup and g1-walk. Largest action error: 2.6e-7 (G1), 2.7e-7 (go1-walk), 3.6e-7 (push), 4.2e-7 (rough and getup). Largest qpos error: 7e-10. (We had to disable the file hash assertion because the file changed; everything else was unchanged.)
- Closed loop in MuJoCo WASM (node), 10 seconds: the dog with command (1,0,0) reaches x=9.26 m and y=0.26 with minimum base height 0.281 m and velocity error 0.0431 for both the original and the widened policy, identical to the printed digits, and likewise for the other three commands. G1 at 0.8 m/s: x=7.11 for both and height 0.742 for both. (The matmul accumulation was float64 in this run.)

### 3.3 Documented negative: long trajectories

In float32 several commands drift: the qpos gap exceeds 1e-3 after about 100 to 400 steps (some commands stay identical for 500 steps). Contact dynamics in walking amplify a 1e-7 error. Even the original in float32 versus the original in float64 drifts in the same way. So: single-step actions match to 1e-7 to 1e-6 and the statistics match, but a frame-by-frame replay of a long trajectory does not match. The system is chaotic, so we say "same function and same behavior" only.

### 3.4 The live page

The widened weeble page (widening happens inside the browser at load time) was loaded in headless Chrome and showed the dog standing (a screenshot we inspected visually), but **we did not test actual walking from the page interface**; the evidence for walking is the node WASM run above. The widened dog costs about 16 ms per control step in JS (original 0.4 ms) against a budget of 20 ms at 50 Hz, so a slow device may only manage slow motion. The weeble and LunarLander page sources are not in this package (see `code/weeble/README.md`).

## 4. Limitations

- Inheritance preserves the function and adds no skill. Without symmetry-breaking noise the new capacity stays dead (see paper 5).
- Single seed for the behavioral tests, and MLP policies only in this paper.
- We run no training. Any later use of inheritance as a warm start is future work outside the scope.
- The JS version of LunarLander approximates Gymnasium and does not match it.

## 5. Related work

- Net2Net: Accelerating Learning via Knowledge Transfer (Chen, Goodfellow, Shlens 2015). https://arxiv.org/abs/1511.05641. It is the mathematical origin of the "Net2WiderNet" rule (copy units and divide the outgoing weights). We do not claim to have invented the rule.
- Our position: applying it to live embodied/RL policies, framing it as a zero-training deployment transform, and closed-loop bit-level verification (original versus widened on the same seeds, in the simulator and in the browser).
