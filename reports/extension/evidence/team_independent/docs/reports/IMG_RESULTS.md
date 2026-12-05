# ImageNet explanation robustness, stage 3a: results (written 2026-11-30)

**Partial reproduction of Table 3**: DenseNet121, zero baseline, LIME / KernelSHAP / Feature Ablation, uncalibrated vs ReCalX,
200 evaluation images. Paper-and-appendix-only track; protocol `SPEC_IMG_r0.md` (r1, r2). ResNet50, ViT, SigLIP and blur were
not run.

## Bottom line
| Explainer | Against Table 3 (primary: shared seeds, Quantus ratio V5) |
|---|---|
| Feature Ablation | **Same direction**; magnitudes differ |
| KernelSHAP | Same direction under shared seeds, **much smaller**; under independent seeds S_AVG shows no difference |
| LIME | **No valid comparison**: about half of the explanations are all zero, so the ratio metric is often undefined |

Table 3's values are not reproduced. Why they differ is unresolved.

## Run and integrity
| Item | Value |
|---|---|
| Files | `img_3a_200.zip` md5 b70b4b7a64e43cccd4cfdabc07aaf177; batch 1 `img_3a_0_100.zip` md5 1856545cf2cc95b3b55aaebce8304fe5 |
| Execution | images 1–100 (2026-11-29, 123.6 min); images 101–200 resumed from batch 1 (118.7 min) |
| Hardware / libraries | Tesla T4; torch 2.11.0+cu130, captum 0.9.0, skimage 0.25.2, torchvision 0.26.0, quantus 0.6.0 |
| Code | `img_robust.py` 6d9707c40773…, `recalx_core.py` 41cdb5eb9cee… (LF sha256; equal to local files) |
| Blocking checks | 14/14 in both batches (per-image checks: 1–100 in batch 1, 101–200 in the final run) |
| Resume | the 100 batch-1 files are array-identical in the final folder |
| Split | evaluation ids match `image_split.json`; disjoint from calibration and pilot images |
| Metrics | recomputed locally from the saved attributions: identical to the Kaggle CSVs |
| Calibration | clean accuracy 0.695; temperatures equal to the pilot's (1.11 in bin 0 to 4.07 in bin 9) |

Calibration NLL falls in every bin (largest: 8.74 → 6.75 in bin 9). That is measured **on the calibration images themselves**
and is not an out-of-sample result.

## Primary variant V5, shared seeds
‖φ(x) − φ(x+ε)‖ / ‖φ(x)‖, mean over images. Difference = ReCalX − uncalibrated, 95% bootstrap interval over images (descriptive,
no multiplicity adjustment). "Lower" = share of images where ReCalX is lower.

| Method | Stat | n | Uncal → ReCalX | Difference [95%] | Lower | Relative change | Paper | Paper change |
|---|---|---|---|---|---|---|---|---|
| Ablation | S_AVG | 200 | 0.536 → 0.493 | −0.043 [−0.065, −0.028] | 88% | −8% | 0.716 → 0.602 | −16% |
| Ablation | S_MAX | 200 | 0.890 → 0.773 | −0.117 [−0.168, −0.078] | 86% | −13% | 0.777 → 0.776 | −0.1% |
| KernelSHAP | S_AVG | 200 | 0.268 → 0.257 | −0.011 [−0.016, −0.006] | 61% | −4% | 1.465 → 1.125 | −23% |
| KernelSHAP | S_MAX | 200 | 0.433 → 0.414 | −0.019 [−0.028, −0.011] | 61% | −4% | 2.649 → 1.535 | −42% |
| LIME (both defined) | S_AVG | 89 | 0.490 → 0.606 | +0.116 [+0.008, +0.256]; median −0.016 | 54% | n/a | 1.174 → 0.952 | −19% |
| LIME (both defined) | S_MAX | 89 | 0.734 → 1.776 | +1.042 [+0.115, +2.713]; median 0.000 | 49% | n/a | 1.649 → 1.101 | −33% |

## Secondary: independent seeds
| Method | Stat | n | Uncal → ReCalX | Difference [95%] | Lower |
|---|---|---|---|---|---|
| KernelSHAP | S_AVG | 200 | 1.395 → 1.396 | +0.002 [−0.005, +0.009] | 45% |
| KernelSHAP | S_MAX | 200 | 2.095 → 2.049 | −0.046 [−0.094, −0.005] | 55% |
| LIME (both defined) | S_AVG | 89 | 1.379 → 1.920 | +0.541 [+0.213, +0.973] | 43% |
| LIME (both defined) | S_MAX | 89 | 2.165 → 5.385 | +3.220 [+1.391, +5.641] | 23% |

Ablation is deterministic: identical to the primary rows.

**Sampling noise floor** (same x, different seed, no input noise): KernelSHAP 1.392 for both predictors, essentially equal to
its independent-seed S_AVG (1.395 / 1.396). With the default 25 samples on 78–193 segments, independent-seed sensitivity is
almost entirely sampling noise.

## LIME: all-zero explanations
| | Uncalibrated | ReCalX |
|---|---|---|
| Images whose clean explanation is all zero (of 200) | 90 | 111 (the same 90 plus 21) |
| Noisy-input explanations all zero (shared seeds) | 46% | 56% |
| Shared seeds: clean zero but some noisy non-zero (ratio x/0) | 14 images | 7 images |

- V5 is undefined when φ(x) = 0. The installed Quantus code divides without a guard and averages with `nanmean`, so x/0 draws
  would give infinity: the paper's definition as implemented there yields no finite LIME mean on these attributions.
- **The as-run `table3_comparison.csv` is misleading for LIME**: my code set such images to NaN, and the two predictor means
  were then taken over different images (110 vs 89), showing "0.647 → 0.606" with a blank interval. On the same 89 images the
  mean is higher with ReCalX. Do not quote the as-run LIME rows.
- The 89-image subset is selected by the explanations themselves; it is not a test of the paper's claim in either direction.
- The pilot already had all-zero LIME explanations on 3 of its 5 images. I did not notice; its LIME figures (r2) rest on 2 images.
- Untested hypothesis: Captum's default Lasso penalty (0.01) with 25 samples zeroes coefficients when probability differences
  are small, and a higher temperature makes them smaller.

## All metric variants (shared seeds, 200 images unless stated)
| Variant | Method | S_AVG uncal → ReCalX | S_MAX uncal → ReCalX | Lower (AVG / MAX) |
|---|---|---|---|---|
| V1 squared, segments | Ablation | 0.0889 → 0.0743 | 0.186 → 0.145 | 54% / 62% |
| V1 | KernelSHAP | 0.00548 → 0.00420 | 0.0127 → 0.0096 | 76% / 76% |
| V1 | LIME | 0.00725 → 0.00229 | 0.0139 → 0.0047 | 60% / 60% |
| V2 squared, pixels | Ablation | 102 → 84.7 | 227 → 178 | 56% / 62% |
| V2 | KernelSHAP | 5.62 → 4.36 | 13.4 → 10.2 | 75% / 76% |
| V2 | LIME | 7.92 → 2.37 | 16.1 → 5.13 | 60% / 60% |
| V3 squared relative | Ablation | 0.642 → 0.453 | 2.01 → 1.23 | 85% / 87% |
| V3 | KernelSHAP | 0.111 → 0.101 | 0.257 → 0.236 | 62% / 63% |
| V3 | LIME (89) | 0.303 → 2.54 | 0.615 → 39.4 | 53% / 46% |
| V4 norm relative, segments | Ablation | 0.544 → 0.502 | 0.886 → 0.771 | 85% / 87% |
| V4 | KernelSHAP | 0.267 → 0.256 | 0.428 → 0.409 | 61% / 63% |
| V4 | LIME (89) | 0.498 → 0.659 | 0.726 → 1.72 | 55% / 46% |

V1 / V2 follow the paper's printed formula. Their mean differences (ReCalX − uncalibrated) are negative with intervals below 0
for all three methods, but they depend on attribution scale, and for LIME an all-zero pair counts as perfectly stable while
ReCalX produces more of those: the LIME decrease is not evidence of robustness. Neither has the magnitude of Table 3.
The primary variant was fixed before the evaluation run and is not changed.

## Stability across the two batches
Ablation and shared-seed KernelSHAP have ReCalX lower in the mean in both halves, for S_AVG and S_MAX. LIME's mean is higher with
ReCalX in both halves.

Class changes: on average 7.0% of noisy inputs change the predicted class (maximum over images 100%); the explained class stays
the clean prediction (I8). No images were removed.

## Limitations and unresolved differences
- One model, one perturbation, 200 images, one noise and explanation seed.
- Not given by the paper, so possible sources of differences (none tested): explainer sample counts and seed handling, SLIC
  settings and reuse, input space of noise and baseline, calibration perturbation details, weights, metric normalisation.
- Post-hoc: the common-subset treatment of undefined values, the zero-explanation counts, medians and halves were added after
  seeing the results. The as-run files are kept unchanged.

## Reproduce the analysis
Extract the two zips to `results/img3a` and `results/img3a_b1`, then run `python analyze_img.py`. Outputs:
`results/img3a/analysis/` (`zero_explanations.csv`, `common_subset.csv`, `halves.csv`).
