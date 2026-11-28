# The Energy Canvas: Importance as Mean Activation Times Output-Weight Norm

![Homunculus family](../cover.jpg)

*The original small fly gives the giant fly the jewel of knowledge: the small one taught the large one without training, and the reverse holds inside the family.*

> Status: internal lab report, 28 November 2026. Falcon-H1-Tiny-90M-Instruct (91,131,072 parameters). Single seed, no training. Numbers come from `results/prune_results.jsonl` (36 rows) and `results/samples.json`.

## Abstract

We define the energy of an internal channel as `mean|activation| x ||W_out column||`, computed on calibration data, and draw it as a colored canvas from red (highest energy) to violet (lowest). On Falcon-H1-Tiny-90M the canvas shows a smooth gradient across MLP neurons, with a few very hot neurons at the top and no sharp edge, while Mamba and attention heads are speckled at the channel level. Pruning by this energy beats random pruning on almost every axis: at 25% of the MLP the CE cost goes from 4.989 to only 5.12 (KL 0.77) versus 6.24 (KL 2.31) for random. The absence of a sharp edge explains why every cut beyond about 10% costs something. Generation samples show that CE hides the real damage: fluency stays and facts are lost.

## 1. Introduction

The user described the layers as a canvas that spreads energy between red and violet. One point we raised in the lab: a large weight alone is not energy, because a channel with a large weight may never activate. The honest map is the weight multiplied by the actual activity.

## 2. Method

- Calibration: 24 sequences x 64 tokens from Tiny Shakespeare (public domain, https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt), 90% for training/calibration and 10% held out for evaluation.
- Importance of an internal channel c in layer L: `S = mean over tokens |a_c| x ||W_out[:, c]||_2`, where `a` is the input to `down_proj` (MLP), `out_proj` (Mamba) or `o_proj` (attention). Aggregated with a `forward_pre_hook`.
- Axes: MLP hidden (768 channels), Mamba heads (24 heads x 32), attention query heads (8 heads, pruned evenly per kv group so the kv heads stay as they are).
- Pruning: keep the top K channels (or the heads with the highest summed energy) and delete the rest. Compared with `random` at the same ratio. For the MLP we also added `merge` (merge the neurons most alike by cosine similarity on [gate|up], summing the down columns; in `code/falcon/prune.py` the merged neuron keeps the gate/up rows of the more important neuron of the pair and does not average them).
- Metrics: val CE on held-out Shakespeare (original 4.989), mean KL(orig||pruned) over 11 diverse prompts (a generalization check outside the calibration text), top-1 agreement, and greedy generation drift on 6 inputs x 24 tokens.

## 3. The energy map (figure)

The attached file: `falcon_energy_map.png`. A 3x3 grid: layers 1, 12 and 22 (counted from 0) x (MLP, Mamba, attention). Color = log of importance, scaled per panel. The MLP is sorted in descending order (top = hottest). White dashed line: everything below it is removed at a 25% cut. Black dashed line: everything below it is removed at a 50% cut. (For attention heads the figure sorts the 8 heads globally, while the actual pruning ranks heads inside each kv group.)

What the map shows:

1. MLP: a smooth gradient, a few very hot neurons at the top, **no sharp edge**. Measured on the stored scores: in layers 1, 12 and 22 the hottest neuron is 8.4x, 14.4x and 34.2x the median, and the ratio between neighboring sorted values at the 25% and 50% cut points is 1.000 to 1.002. Any cut slices through the gradient.
2. Mamba and attention: speckled at the channel level, so cutting a whole head takes hot channels with it.
3. This is a visual description of the importance measure, not separate causal evidence. The evidence is the pruning numbers.

## 4. Results

The full table of importance-versus-random pruning experiments (cut ratio = r, "params kept" is the fraction of total parameters that remains):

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

Reading the table:

1. **Importance beats random** in MLP and Mamba at every ratio. For example MLP at 50%: CE 5.56, KL 2.06 and top-1 0.35 versus 13.14, KL 10.46 and top-1 0.01 for random. Mamba at 50%: 5.30/2.18/0.34 versus 7.56/7.45/0.09.
2. **Attention at 75%**: practically no difference between importance and random (KL 3.55 versus 3.87, top-1 0.20 versus 0.22).
3. **10% per axis is cheap by KL but not free**: Mamba 10% gives KL 0.13 and top-1 0.88, MLP 10% gives KL 0.28 and top-1 0.72. Correction after the audit: the raw generation samples for MLP 10% and all 10% answer the question about the capital of Libya wrongly ("The capital of Libya is Libya"), while Mamba 10% answers "Tripoli". So facts already begin to be lost at 10% in the MLP.
4. **Important correction:** the attention row at 10% (frac = 1.000, KL 0.0, 6/6 identical) **removed no head**. With 4 query heads per kv group, round(4 x 0.9) = 4. We had said earlier that this was a "dead head", and that is not correct; ignore that phrase. The first real attention cut is at 25%.
5. **Breaking point** without training: about 10% per axis is less harmful by KL (with facts starting to be lost in the MLP), 25% is a clear degradation, 50% is broken, 75% is gibberish. Generation rarely stays identical character by character beyond 10%.
6. Even when "75% of one axis is cut", the total parameters remaining are above 0.76 because the rest of the model (embeddings and the other axes) was not pruned.

### 4.1 Combined table: importance versus other methods at 25% and 50% cuts of the MLP

(From paper 2) importance pruning: 25% -> CE 5.12, KL 0.77, top-1 0.57. Behavior-cluster merging: 5.18/0.87/0.61. This means that "what the neuron does" (its activity) is what matters, not the shape of the weights.

### 4.2 Generation samples: original versus 25% cut + Q8

Greedy, 48 tokens, the first three prompts with a chat template and the last three raw text. (Shrunken model: 25% importance pruning on the MLP, then per-row int8.)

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

Honest reading: the shrunken model keeps grammar, topic and form (docstring, Q&A format, poem shape) and loses facts and coherence. The original answers "Tripoli", and the shrunken model does not mention it and invents "Libias" and "Gulf of Liberia". The physics in the first question becomes wrong ("reflecting off the dark sky"). The code collapses into "+ + + +". The prompt "The capital of France is" is raw text for a chat model, so the output of both is gibberish. **CE 5.14 versus 4.99 understates the real damage.**

## 5. Limitations

- Calibration on narrow Shakespeare text. Generalization was checked with 11 diverse prompts, but that is a small number.
- Single seed. No training after pruning (hard constraint), so every curve is pure post-training pruning.
- The importance defined here is not the theoretically optimal measure. We did not test second-order (Hessian-based) methods or GPTQ.
- We did not prune d_state, d_model, head_dim, layers or vocab because there is no clean importance measure for them here.
- Evaluation on 90M only.

## 6. Related work

- Deep Compression (Han et al. 2015): https://arxiv.org/abs/1510.00149, pruning by magnitude, then clustering and quantization.
- GPTQ: https://arxiv.org/abs/2210.17323 and AdaRound: https://arxiv.org/abs/2004.10568, error-guided rounding decisions, outside our current scope because they use compensation or light training.
- Our position: a very simple measure (activity x weight norm) and its direct comparison with random, with clustering and with SVD on the same metrics, showing the gap between CE and facts in the generation samples.
