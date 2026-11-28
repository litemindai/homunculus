# Widening and Its Inverse: Division Is Exact Only Where Multiplication Came First

![Homunculus family](../cover.jpg)

*The original small fly gives the giant fly the jewel of knowledge: the small one taught the large one without training, and the reverse holds inside the family.*

> Status: internal lab report, 28 November 2026. Falcon-H1-Tiny-90M-Instruct (91,131,072 parameters). Single seed, no training.

## Abstract

Widening (duplication-tiling) then shrinking (merging copies) are multiplication and division on the weights. On Falcon-H1-Tiny-90M we showed a **bit-identical** round-trip: 0 differing elements out of 91,131,072 after widening then shrinking, on the axes MLP, attention heads, Mamba heads, Mamba d_state and the residual stream at k=2, on the MLP at k=3, and on the combination MLP+attention+heads+d_state at k=2. On the natural (non-widened) model there are no copies to divide: any shrinking loses information, and the relative round-trip error is 0.45 to 0.52 at 25%, 0.67 to 0.72 at 50%, and 0.84 to 0.87 at 75%. This contrast (0 versus 45% to 87%) is the **limit** of the theory: exact division exists for numbers that came from multiplication.

## 1. Introduction

The user's intuition: "division is like multiplication". Yes, but just as 10 / 2 = 5 is exact and 10 / 3 gives no whole number, exact shrinking is possible only for what came from widening: every cell has identical copies, so we know where it came from. In the original model all cells are different.

## 2. Method

### 2.1 Widening rules (exact) on Falcon-H1

- **MLP hidden**: copy the gate/up rows k times, and copy the down columns while dividing them by k.
- **attention heads (with GQA)**: copy the q and kv heads, and `o_proj / k`. Exact because softmax runs per head.
- **Mamba2 heads**: copy the heads with `out_proj / k`.
- **Mamba d_state**: copy B and C, `D * k`, and `out_proj / k`.
- **residual stream (d_model)**: copy every coordinate k times. RMSNorm does not change because the mean of squares does not change under duplication, and the tied lm_head is corrected with `lm_head_multiplier / k`. This corrects our earlier claim that LayerNorm and the residual stream are a barrier.
- **Cannot be widened exactly** with this method: head_dim in attention (the RoPE frequencies depend on it), the number of layers, and the vocab.

### 2.2 Inverting the operation

Shrinking = merging identical groups: the mean of the gate/up rows and the sum of the down columns. On a model widened with k=2 it returns the original weights.

### 2.3 Measuring the round-trip on the natural model

For each grouping method on the original: `widen(shrink(W))` copies every merged neuron to the members of its group, dividing the down column by the group size, and we measure `||W - widen(shrink(W))|| / ||W||` per layer (max/mean/relative).

## 3. Results

### 3.1 Round-trip on the widened model (bit-exact)

| Widen then shrink | differing elements out of 91,131,072 |
|---|---|
| MLP, k=2 | 0 |
| attention heads, k=2 | 0 |
| Mamba heads, k=2 | 0 |
| Mamba d_state, k=2 | 0 |
| residual stream, k=2 | 0 |
| MLP, k=3 | 0 |
| MLP+attention+heads+d_state together, k=2 | 0 |

Not run: residual at k=3, and all five axes together (a 2 GB memory limit in the test environment, not a failure of the method).

### 3.2 Function accuracy after widening (Falcon-H1-Tiny-90M versus HF transformers float32)

float32 versus float64 noise on the same model: 1.85e-4 on logits of magnitude about 55. Differences from widening:

| Axis | k | max logit diff | fp64 noise for comparison | parameters |
|---|---|---|---|---|
| MLP hidden | 2 | 1.3e-4 | 1.9e-4 | 119.4M |
| MLP hidden | 3 | 2.8e-4 | 1.5e-4 | 148M |
| attention (GQA) | 2 | 1.2e-4 | about 1.85e-4 | |
| attention (GQA) | 3 | about 1.2e-4 | | |
| Mamba heads | 2 | 1.2e-4 | | |
| Mamba heads | 3 | 1.3e-4 | | |
| Mamba d_state | 2 | 1.2e-4 | | |
| Mamba d_state | 3 | 1.4e-4 | | |
| residual stream | 2 | 1.4e-4 | | 182M |
| residual stream | 3 | 2.1e-4 | | 273.2M |
| inner-all (MLP+attn+heads+d_state) | 2 | 1.1e-4 | | 165.5M |

Greedy generation (HF transformers, KV+SSM cache, 15 prompts x up to 48 tokens, 678 tokens): **15/15 identical character by character** for inner-all k=2 (165M), residual k=3 (273M) and MLP k=3 (148M). Correction: we said earlier "14 of 15", and that was an error in my test (the widened model was built without a generation config, so it did not stop at EOS); the correct figure is 15/15.

The JS engine we wrote for the browser: against the original HF float32, max logit diff 6.9e-5 and argmax 12/12. The widened model in JS versus the original in JS: **exactly 0.00e+00** for inner-all k=2 and mlp+res k=2 (12 prompts each) and for d_state k=4 (6 prompts), and 1.1e-5 for heads at k=3 (6 prompts). Our explanation (an inference, not a separate test): the exact zero at k=2 and k=4 is because 1/k is a power of two (the scaling is exact) and the engine accumulates in float64, while at k=3 the fraction 1/3 is inexact.

### 3.3 Round-trip on the natural model

The full error table (different grouping methods, MLP hidden) is in paper 2. Summary: the relative error of gate/up (mean of 24 layers) at a 25% cut: k-means on weights 0.454, random 0.50, importance pruning 0.51, SVD 0.35. At 50%: 0.67 to 0.72. At 75%: 0.84 to 0.87. Lowest layer at 25% (k-means on weights): layer 23 (0.41) and layer 1 (0.42), highest layer 14 (0.48).

**No layer is near zero.** The natural model holds no hidden tiling structure. Importance pruning is not invertible at all (the deleted neurons come back as zeros, and their error is their energy).

### 3.4 The function of the re-widened network

widen(shrink(model)) computes exactly (algebraically) the function of the shrunken model (copy the neurons and divide the down column by the group size), so the CE/KL numbers of the shrunken model apply to it. We did not run a separate forward pass on the re-widened network; this equality is by construction.

## 4. Notes on training (behavior of the added capacity, a short experiment)

These notes come from an earlier small experiment (MLP of the last 4 layers only, on Tiny Shakespeare, 60 AdamW steps, 24 held-out sequences, one seed, k=2 duplication of the MLP). They are included because they bound what "added capacity" means. The current project runs no training.

1. **Dead capacity without noise:** the two copies of a neuron receive an identical gradient (max difference 0.000e+00), and after 60 steps they stay identical character by character (relative difference 0.00e+00). **[Unconfirmed, needs a re-run: these numbers were printed in a run log that was lost and are in no raw file (`train_*.json` holds only val and loss values). We did not re-run training to check them because the project runs no training.]** However long the training, the added capacity would not become useful.
2. **With a small noise (Net2Net, 0.1 x the weight standard deviation):** the copies differ (relative difference 2.5e-2 at zero and reaching 3.9e-2 at lr 1e-3), but the loss gain is very small at step 60: 0.0001 at lr 1e-4 (4.0882 versus 4.0883) and 0.0009 at lr 1e-3 (4.1581 versus 4.1590). **[The copy-difference numbers 2.5e-2 and 3.9e-2 are unconfirmed, need a re-run: they are not in a raw file and were not re-checked.]**
3. **Adam's effect of doubled learning rate:** each copy of a down weight is half the size but takes a full Adam step, so the effective learning rate on that weight is doubled. At lr 1e-4: original val 4.129 and widened 4.088. At lr 1e-3: original 4.1300 and widened without noise 4.1590, with noise 4.1581. The likely explanation (a hypothesis, not proven: there is no control that runs the original at lr 2e-4): the apparent advantage at lr 1e-4 comes from the effective learning rate, not from the capacity, and it is consistent with the direction reversing at lr 1e-3. The difference is 0.04 on 24 sequences and one seed.
4. **The warm start is the value:** the widened model starts at the original's loss (val 4.7441 for both) with no jump, while a randomly initialized MLP of the same size starts at 6.663 and ends after 60 steps at 5.333.
5. We did not prove that added capacity helps. Proving it needs long training on a larger corpus and a comparison with a model of the same size, which is outside the scope and currently forbidden.

## 5. Limitations

- **The symmetry numbers in section 4 (gradient difference, difference of the two copies after 60 steps) are unconfirmed and need a re-run.** What is confirmed from raw files is the val and loss values only.
- Single seed, a single 90M model for the round-trip test. The bit-exact test was done with bf16 weights loaded into float32 (91,131,072 elements compared).
- The residual axis at k=3 and the full combination of all five axes were not run in the round-trip.
- The inference about 0.00e+00 in JS (power of two) was not tested separately.
- No training in any new measurement. The numbers of section 4 come from a very limited earlier experiment.

## 6. Related work

- Net2Net (Chen et al. 2015): https://arxiv.org/abs/1511.05641. Widening networks by copying cells and dividing weights, with noise to break symmetry. This is the mathematical origin, and we do not claim to have invented it.
- Git Re-Basin: https://arxiv.org/abs/2209.04836 (permutation symmetry).
- Our position: applying it to a hybrid architecture (attention + Mamba2 + MLP) on five axes, bit-exact round-trip verification, and measuring its limit on the natural model as a per-layer "tilability score".
