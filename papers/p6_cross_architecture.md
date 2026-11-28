# Cross-Architecture Experiments: MuJoCo Policies, a Driving Model, and a Hybrid LLM

![Homunculus family](../cover.jpg)

*The original small fly gives the giant fly the jewel of knowledge: the small one taught the large one without training, and the reverse holds inside the family.*

> Status: internal lab report, 28 November 2026. Numbers come from the result files and from measurement reports sent today. Single seed, no training.

## Abstract

We applied exact duplication-tiling to three families: (1) MLP control policies (LunarLander, and the Go1 dog and G1 humanoid from weeble on MuJoCo), (2) the small openpilot driving model (34.3M), (3) the hybrid LLM Falcon-H1-Tiny-90M (attention + Mamba2 + MLP, from 91.1M to 273M). Every widening preserved the function within floating-point noise. On Falcon we also measured three shrinking paths without training: importance pruning, clustering/SVD/interpolation, and Q4/Q8 quantization. Conclusion: widening is exact on every architecture tried, but exact shrinking is possible only for widened models, and the natural model has no tiling structure. The best training-free shrinking we found is importance pruning (activity x weight norm) or activity-based clustering (the two are close).

## 1. Introduction

The user's question: does the method apply to different models, on which architectures, and what are its limits? We give the answer for each family with measured results, including the negatives.

## 2. weeble: MuJoCo policies (Go1 and G1) and LunarLander

Measurement details are in paper 1. Summary: LunarLander 4,996 -> 69,124 parameters, 0 of 1000 episodes differ, 96.4% success on 1000 seeds. Go1 192,408 -> 2,735,640 and G1 224,954 -> 2,865,722, logit gap 6.7e-6 and 1.8e-6 in float32, 0 falls in 40 episodes (dog) and 12 episodes (G1), and the WASM equivalence test passed with a maximum action error of 4.2e-7. The negative: long trajectories do not match frame by frame (contact-dynamics chaos, even the original in float32 versus float64).

## 3. openpilot: a driving model (feasibility and accuracy study)

- Working source: https://huggingface.co/commaai/openpilot_driving_models (model card license MIT), the small stateful model `26ada517-d522-4c97-b358-c91c34bf40b1/16384/big_driving_supercombo.onnx`, 69.7 MB, sha256 `350a47ea36e554fb71634c7361b2c2a2a3da07ecb211a4c6cff3d2c3013d1d82`. The model file on master is a git-LFS pointer that cannot be downloaded (the LFS object does not exist).
- Specification: 34.3M parameters (fp16), 441 nodes (61 Conv, 42 Gemm, 42 MatMul, 37 Gelu, 33 LayerNorm, 5 Softmax), two inputs: two camera frames uint8 [2,6,128,256] and state queues. Explanation: https://blog.comma.ai/0112release/ , code: https://github.com/commaai/openpilot (MIT).
- Browser: runs in onnxruntime-web 1.31.1 (single-thread WASM) inside headless Chrome: 2.3 seconds to load, 273 to 342 ms per frame, and the first 8 outputs are bit-identical to Python onnxruntime on the same input. (Python CPU 31 ms per frame. WebGPU was not tested.)
- Exact widening on the ONNX graph: 30 of 37 GELU-MLP blocks were widened 4x (hidden only): 34.3M -> 108.2M parameters. The output difference from the original on random inputs is 0.031 on outputs of magnitude about 69 and 4.9e-4 on the feature state. The control (the original itself with ONNX optimizations disabled versus enabled) gives 0.0625 and 1.9e-3, so the difference is below fp16 noise. Widened CPU time 90 ms versus 31 ms. The widened file is 217 MB, heavy for free hosting.
- Not widened: 6 depthwise conv pairs and one Mul-conv pair (the prototype skipped them, we do not say they are impossible), and also the residual, LayerNorm and attention in that prototype. Falcon work suggests that duplication passes through LayerNorm because its mean and variance do not change when every coordinate is duplicated, but this is untested on this model.
- **No visual driving demo was built.** It would need comma2k19 video (MIT, https://github.com/commaai/comma2k19), YUV processing and path-output parsing, and it would be open-loop (drawing the predicted path on video), not closed-loop driving. Estimated effort 3 to 5 hours. These numbers come from logs of an earlier run in an environment that was later reset. The files can be rebuilt, but the numbers here are from my logs, not from a re-run today.

## 4. Falcon-H1-Tiny-90M

The official model https://huggingface.co/tiiuae/Falcon-H1-Tiny-90M-Instruct: 91,131,072 parameters, 24 layers, each layer combining attention (8 heads, 2 kv, head_dim 64, RoPE), Mamba2 (24 heads, d_state 64) and a gated MLP, hidden 512, vocab 32,768.

### 4.1 Widening accuracy (five axes)

See the detailed table in paper 5. Summary: every axis gives a logit difference of about 1.1e-4 to 2.8e-4 against float32-versus-float64 noise of 1.85e-4, and greedy generation is 15/15 identical for inner-all k=2 (165M), residual k=3 (273M) and MLP k=3 (148M).

### 4.2 Three questions on three models

The same setup (HF transformers float32, chat template, greedy, up to 60 tokens) for three models: the original 91,131,072, inner-all k=2 165,459,840, residual k=3 273,174,720. **6 of 6 pairs (3 questions x 2 widened models versus the original) are identical token by token** (raw file `results/qa_*.json`; correction after the audit: the earlier version said 9 of 9, which was a wrong count). The answers (for the original; the other two are the same):

- "Why is the sky blue? Answer in two sentences." (55 tokens): "The sky appears blue because of the scattering of sunlight by the gases in the Earth's atmosphere, primarily nitrogen and oxygen. The scattering of sunlight by these gases causes the light to be dispersed into its constituent colors, resulting in a blue appearance." (It wrote two sentences separated by a blank line, and the content is average for a 90M model.)
- The train question (60 miles in 1.5 hours): the answer was cut at the 60-token limit before the number appeared, and we did not run with a longer limit, so we do not claim it reaches 40 mph.
- The falcon poem: "In twilight's hush, where desert's glow, A falcon glides, stars in the air. Through winds unseen, it dances with grace, A desert dream, moonlit space."

### 4.3 The live demo page

A page of 5 files (428 KB) downloads the weights (182 MB) from Hugging Face on click and widens them inside the browser. It was tested locally in headless Chrome with a real download: 30-token generation for the original and the widened model: 30/30 identical, max logit diff 0.00e+00, 165.5M parameters, 125 ms/token for the original and 226 ms/token for the widened one. Only the MLP axis (119.4M) and inner-all k=2 were tested in the browser; residual was tested in node only. An attempt to host it on demo-6776: the five files work but the weight download from Hugging Face failed (`Failed to fetch`) in the checker's browser, and we added a fallback path to the hf-mirror.com mirror (we checked CORS and size). We did not confirm that the hosted page works after the fix at the time of writing this report.

### 4.4 Training-free shrinking (MLP hidden measurements and the other axes)

Metrics: val CE, KL, top-1 and generation drift. The original: CE 4.989, KL 0 and top-1 1.0.

#### a) Importance versus random pruning on each axis (paper 3)

| config (axis:method:cut) | params kept | val CE | KL(orig||pruned) | top-1 agree | gen identical (of 6) | gen prefix frac |
| --- | --- | --- | --- | --- | --- | --- |
| mlp:random:0.1 | 0.969 | 6.42 | 2.49 | 0.40 | 0 | 0.07 |
| mlp:importance:0.1 | 0.969 | 4.95 | 0.28 | 0.72 | 0 | 0.12 |
| mlp:merge:0.1 | 0.969 | 7.76 | 4.68 | 0.14 | 0 | 0.01 |
| mlp:random:0.25 | 0.922 | 6.24 | 2.31 | 0.42 | 0 | 0.08 |
| mlp:importance:0.25 | 0.922 | 5.12 | 0.77 | 0.57 | 0 | 0.07 |
| mlp:merge:0.25 | 0.922 | 10.25 | 7.26 | 0.06 | 0 | 0.00 |
| mlp:random:0.5 | 0.845 | 13.14 | 10.46 | 0.01 | 0 | 0.00 |
| mlp:importance:0.5 | 0.845 | 5.56 | 2.06 | 0.35 | 0 | 0.07 |
| mlp:merge:0.5 | 0.845 | 11.72 | 8.24 | 0.01 | 0 | 0.00 |
| mlp:random:0.75 | 0.767 | 15.80 | 12.92 | 0.00 | 0 | 0.00 |
| mlp:importance:0.75 | 0.767 | 6.24 | 3.31 | 0.22 | 0 | 0.02 |
| mlp:merge:0.75 | 0.767 | 17.60 | 13.48 | 0.00 | 0 | 0.00 |
| attn:random:0.1 | 1.000 | 4.99 | 0.00 | 1.00 | 6 | 1.00 |
| attn:importance:0.1 | 1.000 | 4.99 | 0.00 | 1.00 | 6 | 1.00 |
| attn:random:0.25 | 0.965 | 5.81 | 1.08 | 0.53 | 0 | 0.06 |
| attn:importance:0.25 | 0.965 | 5.06 | 0.53 | 0.65 | 0 | 0.05 |
| attn:random:0.5 | 0.931 | 7.28 | 2.98 | 0.28 | 0 | 0.01 |
| attn:importance:0.5 | 0.931 | 5.76 | 1.63 | 0.47 | 0 | 0.03 |
| attn:random:0.75 | 0.896 | 7.70 | 3.87 | 0.22 | 0 | 0.00 |
| attn:importance:0.75 | 0.896 | 7.48 | 3.55 | 0.20 | 0 | 0.00 |
| mamba:random:0.1 | 0.974 | 5.16 | 0.92 | 0.60 | 0 | 0.09 |
| mamba:importance:0.1 | 0.974 | 4.94 | 0.13 | 0.88 | 0 | 0.17 |
| mamba:random:0.25 | 0.921 | 5.60 | 1.90 | 0.45 | 0 | 0.07 |
| mamba:importance:0.25 | 0.921 | 4.98 | 0.71 | 0.59 | 0 | 0.10 |
| mamba:random:0.5 | 0.843 | 7.56 | 7.45 | 0.09 | 0 | 0.00 |
| mamba:importance:0.5 | 0.843 | 5.30 | 2.18 | 0.34 | 0 | 0.07 |
| mamba:random:0.75 | 0.764 | 8.56 | 9.62 | 0.04 | 0 | 0.00 |
| mamba:importance:0.75 | 0.764 | 5.90 | 4.07 | 0.22 | 0 | 0.05 |
| all:random:0.1 | 0.943 | 6.68 | 2.72 | 0.37 | 0 | 0.03 |
| all:importance:0.1 | 0.943 | 4.93 | 0.40 | 0.72 | 0 | 0.10 |
| all:random:0.25 | 0.809 | 7.67 | 4.00 | 0.17 | 0 | 0.01 |
| all:importance:0.25 | 0.809 | 5.40 | 2.12 | 0.34 | 0 | 0.01 |
| all:random:0.5 | 0.618 | 18.50 | 14.43 | 0.00 | 0 | 0.00 |
| all:importance:0.5 | 0.618 | 7.38 | 5.05 | 0.15 | 0 | 0.00 |
| all:random:0.75 | 0.427 | 21.65 | 17.90 | 0.00 | 0 | 0.00 |
| all:importance:0.75 | 0.427 | 11.20 | 9.24 | 0.00 | 0 | 0.00 |

#### b) Method comparison on MLP hidden: importance, random, clustering, refit, interpolation, SVD (paper 2)

| method:cut | params kept | val CE | KL | top-1 | gen identical | round-trip rel. error gate/up (mean of 24 layers) | round-trip rel. error down (mean) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| act+rf:0.25 | 0.922 | 5.13 | 1.16 | 0.49 | 0 | 0.515 | 0.773 |
| act:0.25 | 0.922 | 5.18 | 0.87 | 0.61 | 0 | 0.515 | 0.548 |
| gu+rf:0.25 | 0.922 | 6.73 | 4.47 | 0.16 | 0 | 0.454 | 1.279 |
| gu:0.25 | 0.922 | 9.45 | 5.48 | 0.32 | 0 | 0.454 | 0.479 |
| gud:0.25 | 0.922 | 7.24 | 3.93 | 0.28 | 0 | 0.457 | 0.461 |
| imp+rf:0.25 | 0.922 | 5.07 | 1.13 | 0.50 | 0 | 0.511 | 0.689 |
| imp:0.25 | 0.922 | 5.12 | 0.77 | 0.57 | 0 | 0.511 | 0.486 |
| interp:0.25 | 0.922 | 8.20 | 5.56 | 0.19 | 0 | 0.499 | 0.502 |
| interps:0.25 | 0.922 | 8.38 | 4.28 | 0.24 | 0 | 0.498 | 0.499 |
| rand:0.25 | 0.922 | 6.24 | 2.31 | 0.42 | 0 | 0.500 | 0.499 |
| svd:0.25 | 0.922 | 8.86 | 6.01 | 0.10 | 0 | 0.354 | 0.339 |
| act+rf:0.5 | 0.845 | 5.42 | 2.26 | 0.35 | 0 | 0.716 | 0.989 |
| act:0.5 | 0.845 | 5.74 | 2.23 | 0.35 | 0 | 0.716 | 0.750 |
| gu+rf:0.5 | 0.845 | 7.32 | 5.31 | 0.13 | 0 | 0.666 | 1.698 |
| gu:0.5 | 0.845 | 11.34 | 8.98 | 0.06 | 0 | 0.666 | 0.691 |
| gud:0.5 | 0.845 | 9.51 | 6.89 | 0.10 | 0 | 0.672 | 0.675 |
| imp+rf:0.5 | 0.845 | 5.48 | 2.11 | 0.39 | 0 | 0.719 | 0.942 |
| imp:0.5 | 0.845 | 5.56 | 2.06 | 0.35 | 0 | 0.719 | 0.705 |
| interp:0.5 | 0.845 | 12.39 | 10.64 | 0.03 | 0 | 0.706 | 0.707 |
| interps:0.5 | 0.845 | 11.42 | 7.28 | 0.06 | 0 | 0.706 | 0.706 |
| rand:0.5 | 0.845 | 13.14 | 10.46 | 0.01 | 0 | 0.709 | 0.709 |
| svd:0.5 | 0.844 | 10.14 | 7.22 | 0.08 | 0 | 0.497 | 0.489 |
| act:0.75 | 0.767 | 6.77 | 3.66 | 0.21 | 0 | 0.868 | 0.894 |
| gu+rf:0.75 | 0.767 | 8.47 | 6.76 | 0.04 | 0 | 0.837 | 3.011 |
| gu:0.75 | 0.767 | 12.92 | 9.76 | 0.07 | 0 | 0.837 | 0.857 |
| gud:0.75 | 0.767 | 10.52 | 8.29 | 0.05 | 0 | 0.844 | 0.843 |
| imp+rf:0.75 | 0.767 | 6.02 | 3.25 | 0.24 | 0 | 0.875 | 1.099 |
| imp:0.75 | 0.767 | 6.24 | 3.31 | 0.22 | 0 | 0.875 | 0.871 |
| interp:0.75 | 0.767 | 15.31 | 11.41 | 0.04 | 0 | 0.865 | 0.866 |
| interps:0.75 | 0.767 | 11.57 | 6.74 | 0.08 | 0 | 0.865 | 0.865 |
| rand:0.75 | 0.767 | 15.80 | 12.92 | 0.00 | 0 | 0.868 | 0.867 |
| svd:0.75 | 0.766 | 11.25 | 7.43 | 0.05 | 0 | 0.680 | 0.686 |

#### c) Quantization and stacking (paper 4)

| config | params kept | val CE | KL | top-1 | gen identical | gen prefix frac |
| --- | --- | --- | --- | --- | --- | --- |
| Q4 alone (per-row symmetric int4, all layer weights) | 1.000 | 6.94 | 3.62 | 0.35 | 0 | 0.02 |
| q8 | 1.000 | 5.00 | 0.032 | 0.90 | 0 | 0.49 |
| q8>imp:0.25 | 0.922 | 5.14 | 0.844 | 0.55 | 0 | 0.08 |
| q8>imp:0.5 | 0.845 | 5.58 | 2.116 | 0.35 | 0 | 0.06 |
| imp>q8:0.25 | 0.922 | 5.14 | 0.844 | 0.55 | 0 | 0.08 |
| imp>q8:0.5 | 0.845 | 5.58 | 2.132 | 0.34 | 0 | 0.06 |
| imp>q4:0.25 | 0.922 | 6.95 | 4.385 | 0.22 | 0 | 0.03 |
| q4>imp:0.25 | 0.922 | 7.05 | 4.359 | 0.25 | 0 | 0.05 |

#### d) Ordered interpolation (paper 2)

| ordering:binning:cut | val CE | KL | top-1 |
| --- | --- | --- | --- |
| nn:hard:0.25 | 7.26 | 4.60 | 0.26 |
| nn:soft:0.25 | 7.02 | 4.73 | 0.18 |
| pca:hard:0.25 | 8.07 | 3.74 | 0.24 |
| pca:soft:0.25 | 8.99 | 7.19 | 0.09 |
| nn:hard:0.5 | 9.51 | 7.22 | 0.08 |
| nn:soft:0.5 | 9.51 | 7.22 | 0.08 |
| pca:hard:0.5 | 11.15 | 7.61 | 0.06 |
| pca:soft:0.5 | 11.67 | 8.15 | 0.05 |

### 4.5 Generation samples: original versus 25% cut + Q8

**1. Prompt:** `Why is the sky blue? Answer in two sentences.`

- Original: "The sky appears blue because of the scattering of sunlight by the gases in the Earth's atmosphere, primarily nitrogen and oxygen.\n\nThe scattering of sunlight by these gases causes the light to be dispersed into its constituent colors,"
- Pruned 25% + Q8: "The blue color of the sky is a result of sunlight reflecting off the dark sky. This light reflects off the dark clouds, scattering blue light, which is colorless and dark.\n\nThe blue light, or blue color, is a"

**2. Prompt:** `Write a short poem (4 lines) about a falcon flying over the desert.`

- Original: "In twilight's hush, where desert's glow,  \nA falcon glides, stars in the air.  \nThrough winds unseen, it dances with grace,  \nA desert dream, moonlit space"
- Pruned 25% + Q8: "Falco's wings glide,  \nThrough desert's canvas,  \nThrough azulos and sandy waves,  \nThrough winds that whisper low.\n\nWith wings unyielding, they sail,  \nThrough stormy"

**3. Prompt:** `What is the capital of Libya?`

- Original: "The capital of Libya is Tripoli. It is the largest city in Libya and serves as the administrative center of the country."
- Pruned 25% + Q8: "The capital of Libya is located in the country's capital city, which is known as Libias. Libias is the capital city of Libya, situated on the coastline of the Gulf of Liberia. Its capital is a"

**4. Prompt:** `The capital of France is`

- Original: " $1.5 billion.\n\n**Q2: What is the significance of the 1999 Paris Agreement on climate change?**  \n**A2:** The 1999 Paris Agreement aims to limit global warming to"
- Pruned 25% + Q8: " a significant asset, accounting for over 50% of its GDP.\n\n**Q3:** What is the primary purpose of the French government?  \nA capital  \nA capital  \n\n**Q4:** Which of the following is a capital"

**5. Prompt:** `Once upon a time, a small robot`

- Original: "ic arm was used to perform tasks that required precise control.\n\n**Q2: What was the primary challenge in using a robotic arm for tasks like cutting?**  \n**A2:** The primary challenge was achieving precise control over the arm"
- Pruned 25% + Q8: "ic arm can be designed to perform tasks that are not easily accessible.\n\n### Problem Statement\nA robotic arm is designed to perform tasks that require precise movements in a complex environment. The arm has a unique feature of its motion, which"

**6. Prompt:** `def fibonacci(n):\n    `

- Original: "\"\"\"\n    Generate a list of Fibonacci numbers up to the nth number.\n    \n    Args:\n    n (int): The number of Fibonacci numbers to generate.\n    \n    Returns:\n    list: A list containing the"
- Pruned 25% + Q8: "\"\"\"\n    Returns the nth Fibonacci number.\n    For n where 2 ≤ n ≤ + + + + + + .\n    If n that is not a Fibonacci number it returns "


## 5. Limitations

- One seed in all experiments. No training on any path (a hard constraint), so every curve is post-training.
- One LLM of size 90M. We do not know whether the results generalize to larger models.
- CE on the narrow Shakespeare text understates the real damage: the generation samples show loss of facts (Tripoli becomes "Libias") despite CE 5.14 versus 4.99. KL on 11 diverse prompts is our most honest check, and it is a small set.
- The new shrinking paths (clustering, SVD, interpolation, refit, quantization) cover MLP hidden only. Importance pruning covered MLP, Mamba and attention.
- The act+refit combination at 75% did not complete (killed by an out-of-memory error from a concurrent run), and the other 32 settings are complete and valid.
- No full compensation method: only one least-squares step to refit down_proj, a closed-form solution and not training, and it overfits the calibration data (KL 1.13 versus 0.77 at 25%).
- We did not measure real quantized running speed. openpilot: no visual demo, and the numbers come from logs from before the environment reset.
- The hosted Falcon page has not been confirmed to work fully.

## 6. Related work and our position

- Net2Net: https://arxiv.org/abs/1511.05641. The mathematical origin of cell tiling and weight division. **Our position: the novelty is not in the rule** but in (1) applying it to embodied/RL policies that can be watched, (2) framing it as a zero-training deployment transform, (3) bit-exact closed-loop verification (original versus widened in the simulator and the browser, and round-trip 0 over 91,131,072 weights), (4) extending the rule to a hybrid architecture (Mamba2, GQA and the residual stream) and measuring its limit on the natural model.
- GPTQ: https://arxiv.org/abs/2210.17323 and AdaRound: https://arxiv.org/abs/2004.10568 (rounding decisions guided by error).
- Deep Compression: https://arxiv.org/abs/1510.00149 (pruning, clustering and quantization).
- Git Re-Basin: https://arxiv.org/abs/2209.04836 (permutation symmetry between neurons).
- SVD gives the best low-rank approximation under the energy norm (a standard theorem, no link given).

## 7. Future work (outside the current scope, forbidden by the user's constraint "no training")

These ideas could return later only if the constraint is lifted: training with weight sharing in the cluster structure, full GPTQ-style compensation, and distillation. We do not recommend them now.
