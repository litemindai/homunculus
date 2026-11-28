# A Visual-Geometric View of Weights: Draw the Model, Do Not Train It

![Homunculus family](../cover.jpg)

*The original small fly gives the giant fly the jewel of knowledge: the small one taught the large one without training, and the reverse holds inside the family.*

> Status: internal lab report, 28 November 2026. Numbers come from `results/clust2_results.jsonl` and `results/clust4_results.jsonl` and from the shrinking files. MLP hidden dimension only in the new shrinking experiments. Single seed, no training.

## Abstract

We describe tiling as a geometric operation on weight space: a weight matrix is an image, and widening is **nearest-neighbor upsampling** of the rows, with a 1/k scale on the outgoing matrix. Its inverse, shrinking, is **area-average downscaling**. On a tiled (blocky) image the inverse is exact: round-trip error 0 over 91,131,072 weights. On the natural model Falcon-H1-Tiny-90M the image is not tiled: the relative round-trip error is 0.45 to 0.52 at a 25% cut, 0.67 to 0.72 at 50% and 0.84 to 0.87 at 75% (SVD, which is a low-rank approximation and not a tiling test, gives lower values). We tried shrinking the canvas by interpolation with a smart ordering of neurons (nearest-neighbor chain and PCA on neuron activity) and with hard and soft binning: ordering sometimes helps, but the result stays far from importance pruning (KL 3.74 to 7.19 at 25% versus 0.77; pca soft at 7.19 is worse than interpolation without ordering at 5.56). The "shrink the image" idea did not work on the natural model, and this is the limit that draws the boundary of the theory.

## 1. Introduction: the weight canvas

A suggestion from the user: think of the layers as a canvas on which energy is spread from red to violet, the numbers between are gradients, and shrinking is drawing a smaller copy of the canvas. This is a useful frame because it gives two measurable questions: (1) is the canvas tiled to begin with? (2) if not, can reordering the rows make it close to tiled?

## 2. Method

For an MLP layer with matrices `gate` and `up` (768 x 512) and `down` (512 x 768) in Falcon-H1-Tiny-90M, we split the neurons into K groups and then:

- the new `gate` and `up` = the **mean** of the group's rows (this is the area average);
- the new `down` = the **sum** of the group's columns (this is the 1/k scale inverted: when the copies are identical, the sum is k times the original column).

If a group consists of exactly identical copies the result is exact. Otherwise the approximation is the measured error.

Grouping methods compared (same metrics and data):

- `interp`: neighbors by original index (the order is arbitrary).
- `interps`: order by importance, then group neighbors.
- `nn`: order by a nearest-neighbor chain on cosine similarity of activation profiles over the calibration data, then group neighbors.
- `pca`: order by the first principal component of the activation profiles.
- `hard`: integer bins. `soft`: fractional overlap between bins (rescaling like images).
- `SVD`: low-rank approximation of each matrix with the same parameter budget (optimal in the energy sense).
- `gu`, `gud` and `act`: k-means on gate+up weights, on gate+up+down weights, or on activation profiles.
- `+rf` ("refit"): after grouping, `down_proj` is re-solved by a closed-form regularized least-squares fit against the original MLP output on 96 sequences from the training split (`refit` in `code/falcon/clust.py`). It is not gradient training, but it uses calibration data.

Metrics: val CE on held-out Shakespeare text (original 4.989), KL(orig||pruned) averaged over 11 diverse prompts, top-1 agreement, and greedy generation drift on 6 inputs. Calibration on 24 sequences x 64 tokens of Shakespeare.

## 3. Results

### 3.1 Full shrinking table on MLP hidden (clust2)

round-trip = the relative error ||W - widen(shrink(W))|| / ||W||, where widen copies every merged neuron to its group members (the down column divided by the group size).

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

### 3.2 Ordering the canvas before interpolation (clust4)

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

Comparisons at the same size (25% cut): interpolation without ordering KL 5.56, CE 8.20 and top-1 0.19; ordering by importance 4.28/8.38/0.24 (interps); importance pruning 0.77/5.12/0.57; behavior-cluster merging 0.87/5.18/0.61.

### 3.3 Reading the results

1. **The natural canvas is not tiled.** The round-trip error does not go below about 0.41 in any layer at a 25% cut for the grouping methods (lowest 0.408 with k-means on gate+up; the table below is for gud). SVD is not a grouping method and its error is lower (lowest layer 0.293) because it is a low-rank approximation, not a tiling structure. A tiled matrix built by widening gives exactly 0. Reference control: a random Gaussian 768x1024 matrix with the same k-means gives 0.481 at 25%, 0.690 at 50% and 0.853 at 75%, against 0.454, 0.666 and 0.837 for the natural model's weights (gate+up k-means), so the natural model is only slightly farther from tiling than random noise is.
2. **Smart ordering helps partially.** KL at 25% falls from 5.56 (no ordering) to 3.74 (pca hard) and 4.60 (nn hard), and at 50% from 10.64 to 7.22 (nn). But it stays much worse than importance pruning (0.77 and 2.06). Our interpretation (not tested by a separate experiment): a one-dimensional ordering cannot make every neuron adjacent to its most similar neurons, and free clustering (k-means) picks better groups than contiguous windows.
3. **Soft does not beat hard.** At 25%: nn soft CE 7.02 but KL 4.73 and top-1 0.18, against nn hard 7.26/4.60/0.26. At 50% the two are identical (9.51/7.22/0.08) because the bins coincide exactly at a multiple of 2. pca soft is worse than pca hard. No clear winner within the noise of one seed.
4. **SVD, the optimal version of the energy idea, also loses** at the same budget: KL 6.01 at 25% and 7.22 at 50%. The energy in this model is not low-rank across the matrix; it is concentrated in specific neurons according to their activity, and that is what importance pruning preserves.

### 3.4 Round-trip error per layer (gud, 25% cut)

| layer | rel. error gate/up | max abs error gate/up |
| --- | --- | --- |
| 0 | 0.461 | 0.442 |
| 1 | 0.420 | 0.512 |
| 2 | 0.450 | 0.380 |
| 3 | 0.453 | 0.333 |
| 4 | 0.453 | 0.381 |
| 5 | 0.460 | 0.578 |
| 6 | 0.442 | 0.326 |
| 7 | 0.456 | 0.540 |
| 8 | 0.434 | 0.378 |
| 9 | 0.439 | 0.372 |
| 10 | 0.459 | 0.388 |
| 11 | 0.474 | 0.387 |
| 12 | 0.472 | 0.490 |
| 13 | 0.470 | 0.505 |
| 14 | 0.475 | 0.444 |
| 15 | 0.472 | 0.601 |
| 16 | 0.471 | 0.493 |
| 17 | 0.467 | 0.474 |
| 18 | 0.471 | 0.661 |
| 19 | 0.475 | 0.538 |
| 20 | 0.470 | 0.623 |
| 21 | 0.461 | 0.842 |
| 22 | 0.452 | 0.696 |
| 23 | 0.409 | 0.640 |

No layer is close to the invertible space: the lowest relative error is 0.409 (layer 23) and the highest 0.475 (layer 14). The variation between layers is very small, so there is no "discovered layer" that is nearly tiled in the natural model.

## 4. Limitations

- MLP hidden only. The geometric picture was not tested on attention and Mamba with these methods.
- The identity "re-widening gives the same function as the shrunken model" is true by algebraic construction (copy the neurons and divide the down column by the group size), but we **did not run a separate forward pass** on the re-widened network. The CE and KL numbers are for the shrunken model.
- Everything is without training (hard constraint). One seed for k-means and for calibration. Calibration on a narrow text (Shakespeare) with a generalization check on 11 diverse prompts.
- The nn ordering is a greedy chain, not an optimal solution of the ordering problem (TSP-like).
- The attached file `falcon_energy_map.png` is the visual representation of neuron importance (see paper 3).

## 5. Related work

- Net2Net (2015): https://arxiv.org/abs/1511.05641. Copy units and divide the outgoing weights (Net2WiderNet).
- Git Re-Basin: Merging Models Modulo Permutation Symmetries (2022): https://arxiv.org/abs/2209.04836. The basis for the idea that neuron order is arbitrary (permutation symmetry), which is why adjacency by index means nothing before reordering.
- Deep Compression (2015): https://arxiv.org/abs/1510.00149. Weight sharing by clustering.
- SVD as the optimal low-rank approximation (the Eckart-Young theorem; a standard result, no link given).
- Our position: framing tiling as image upscaling and downscaling, with the round-trip error measured as a per-layer "tilability score", and a direct search for any nearly tiled layer (we found none).
