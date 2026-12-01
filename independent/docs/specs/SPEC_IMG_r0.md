# ImageNet explanation robustness, reduced version: protocol r0 (2026-11-29)

**Scope (approved by the user, 2026-11-29): stages 0–3a only.** A **partial** reproduction of Table 3: one model (DenseNet121),
one perturbation (zero baseline), three explainers, uncalibrated vs ReCalX. It matches the proposal's optional image check.
ResNet50, ViT, SigLIP and blur (stages 3b/3c) are not part of this work. New work after the frozen v2 archive.
Labels: **[P]** paper, **[A]** assumption, **[D]** deviation, **[L]** taken from a library the paper names.

## Stages
| Stage | Content | Gate before the next stage |
|---|---|---|
| 0 | this protocol | — |
| 1 | pilot: calibration fit, checks, 5 pilot images, speed, library defaults | all blocking checks pass |
| 2 | fix the primary metric variant from the library source; record as r1 | frozen before any 3a result |
| 3a | 200 evaluation images | — |
| 4 | analysis and comparison with Table 3 | — |

## What the paper specifies [P] (App. B.1, B.3, B.5; Table 3)
- DenseNet121 from torchvision with pretrained weights.
- ReCalX: B = 10 bins; 200 validation images per bin, M = 5; temperatures by L-BFGS on cross-entropy. Perturbation: zero baseline
  ("the default choice" of Captum).
- LIME, KernelSHAP, Feature Ablation, default Captum implementation; feature mask of 200 SLIC segments.
- S_AVG = mean, S_MAX = max over ε of ‖φ(x) − φ(x+ε)‖²₂; 50 corruptions ε ~ U[−0.1, 0.1]; metrics "based on their implementation
  in Quantus"; average over 200 validation images not used for recalibration.

Table 3, DenseNet121, zero baseline (uncalibrated → ReCalX): S_AVG LIME 1.174 → 0.952, KernelSHAP 1.465 → 1.125, Ablation
0.716 → 0.602; S_MAX LIME 1.649 → 1.101, KernelSHAP 2.649 → 1.535, Ablation 0.777 → 0.776.

## Settings the paper does not give
| # | Setting | Choice | Label |
|---|---|---|---|
| I1 | Weights and preprocessing | torchvision `IMAGENET1K_V1` and its own transforms | A + L |
| I2 | Input space | explanations, zero baseline and noise act on the normalised model input; Captum default baseline 0 (= mean colour) | A |
| I3 | Noise | independent per element, same ε for both predictors; not clipped | A |
| I4 | Segmentation | `skimage.segmentation.slic` on the preprocessed image in [0,1], n_segments = 200, other parameters default; computed on x and **reused for x+ε** | A + L |
| I5 | Image split | seeded permutation of the validation set: 200 calibration, then 200 evaluation, then 5 pilot images (all disjoint) | A |
| I6 | Calibration perturbations | features = the SLIC segments; for each image and bin 5 draws: count uniform over the bin's admissible counts, then segments at random; one set of 10,000 perturbed inputs (the same 200 images in every bin) | A |
| I7 | Severity during explanation | number of segments that differ from the current input / d; bin rule as the tabular work (min(⌊k·10/d⌋, 9)); the unperturbed input uses bin 0 | A |
| I8 | Explained output | softmax probability (temperature-scaled for ReCalX) of the class the uncalibrated model predicts on the clean x; fixed for all x+ε and both predictors; class changes recorded | A |
| I9 | Captum parameters | library defaults (n_samples, surrogate model, kernel, ablation); only `perturbations_per_eval` is set, for speed | L |
| I10 | Randomness | **primary: shared**: the same seed per (image, method) for x, every x+ε and both predictors. The paper does not say. The pilot also runs independent seeds and a repeat of φ(x) with another seed (sampling noise floor); the primary choice does not change after seeing them | A |
| I11 | Logits | both predictors use the same cached logits (input checksums compared); float32 | A |

## Metrics
Saved per image and method: φ per segment for x and 50 x+ε, segment pixel counts, target, predicted classes. Every variant below
is computed from these and **all are reported**:
V1 squared ℓ2 over segments; V2 squared ℓ2 over pixels (3 channels); V3 V1 / ‖φ(x)‖²; V4 ‖φ(x)−φ(x+ε)‖ / ‖φ(x)‖.
**Stage 2 rule:** the primary comparison with Table 3 uses the variant that matches the definition found in the installed Quantus
source (added as V5 if none of V1–V4 matches). It is chosen from the source code alone, never by which variant favours ReCalX or
comes closest to the paper's numbers.

## Checks (blocking)
Clean accuracy on the calibration images > 0.65 (catches a wrong label mapping); temperatures finite and positive; argmax unchanged
by temperature; calibration, evaluation and pilot images disjoint; severity count correct on constructed perturbations; one ablation
value recomputed by hand; replayed inputs identical to recorded inputs; attributions constant within a segment.

## Source use
Installed library source and signatures (Captum, scikit-image, torchvision, Quantus) are consulted because the paper specifies those
libraries and their defaults. No author code. The pilot saves what was read (`library_info.txt`).

## Reporting
Per method and predictor: mean over images of S_AVG and S_MAX, paired difference ReCalX − uncalibrated, share of images where ReCalX
is lower, class-change rate, runtime. Described as a partial reproduction of Table 3; negative results kept.

## Implementation record (before any run on ImageNet)
- Code `img_robust.py` (LF sha256 68379f75254fe2c7…), notebook `img_pilot.ipynb` (f5dc63772d8363ce…), `recalx_core.py` unchanged (41cdb5eb9cee26a6…).
- Local tests with SYNTHETIC images, a tiny model and stand-in explainers passed (severity counting, calibration masks, logit replay,
  seed sharing, hand-checked ablation value, metric variants, resume, data search and label mapping).
- **Not tested locally:** torchvision loading and preprocessing, SLIC, the Captum explainers, GPU execution (libraries not installed).
  The pilot is their first run; its blocking checks cover severity counting and replay.
- The user approved stages 0–3a, which include reading the named libraries' defaults. Reading happens in the pilot notebook.
- Pilot images are separate from the 200 evaluation images.


## r1: stage 2 decisions (frozen 2026-11-29, written before any pilot metric file was opened)
Evidence used: `results/imgp/library_info.txt`, `checks.csv`, `calibration.csv`, `timing_per_image.csv`, `run_info.json`.
**Not opened at the time of writing:** `metrics_*.csv` and the attribution files.

**What the installed libraries do** [L]
- Quantus `AvgSensitivity` / `MaxSensitivity`: per noise draw ‖φ(x) − φ(x+ε)‖₂ / ‖φ(x)‖₂ on the **flattened attribution array**
  (Frobenius norm, **not squared**, divided by the norm of the clean explanation); mean (AVG) or max (MAX) over draws;
  `abs=False`, `normalise=False`; noise U[−lower_bound, +lower_bound] (default 0.2 and 200 draws; the paper's 0.1 and 50 are used).
- Captum 0.9.0: LIME n_samples = **25**, Lasso(alpha = 0.01), exponential cosine kernel, Bernoulli(0.5) sampling; KernelSHAP
  n_samples = 25; default baseline 0. (An earlier cost estimate of mine assumed 50 LIME samples.)
- scikit-image 0.25.2 `slic`: compactness 10, defaults otherwise; 123–177 segments on the pilot images.

**Decisions**
| # | Decision |
|---|---|
| R1 | **Primary variant V5** = ‖Δ‖₂ / ‖φ(x)‖₂ over the pixel-level attribution array (Captum returns pixel-shaped arrays and Quantus flattens them): √(Σ_s n_s Δ_s²) / √(Σ_s n_s φ_s²), n_s = pixels in segment s. None of V1–V4 is exactly this (V4 weights segments equally), so it is added, as the r0 rule requires |
| R2 | V1–V4 stay and are all reported. V1 / V2 are the paper's printed formula, which **conflicts** with the Quantus implementation the paper says it relies on |
| R3 | Seeds: primary shared (I10), unchanged. 3a runs the shared mode and one repeat of φ(x) with another seed (noise floor) |
| R4 | float32 (I11) unchanged. Pilot speed: 301 images/s float32, 663 fp16; projected 3a time 3.0 h on one T4 |
| R5 | 3a recomputes the calibration with the same seeds and must reproduce the pilot temperatures (relative tolerance 1e-3, blocking) |
| R6 | 200 evaluation images, none seen before |

Pilot checks: 12/12 passed; calibration-image clean accuracy 0.695; temperatures 1.11 (bin 0) to 4.07 (bin 9); no predicted-class
change under the noise on the five pilot images.

## r2: amendment AFTER viewing the pilot metrics (2026-11-29, before any evaluation image)
**What was seen** (5 pilot images, primary variant V5, mean S_AVG): repeating φ(x) with only a different seed gives 1.32 (LIME) and
1.33 (KernelSHAP) for the uncalibrated model, with no input noise at all. With shared seeds the input-noise sensitivity is 0.41 and
0.30; with independent seeds 1.30 and 1.33. Ablation has no randomness (identical under both modes, repeat 0). So for the two
sampling explainers, independent-seed sensitivity is mostly sampling noise. n = 5 supports no conclusion about ReCalX.
**Change:** 3a also runs **independent seeds as a secondary condition** for LIME and KernelSHAP (ablation is not recomputed).
**Unchanged:** primary = shared seeds (I10) and primary variant V5 (R1). Note for interpretation: calling Quantus with an explainer and no
seed control, as library defaults do, corresponds to independent sampling; this was recognised after the pilot and does not move
the primary choice. Both are reported. This supersedes R3 and the 3.0 h estimate: about 4.2 h.

Code for 3a: `img_robust.py` (LF sha256 6d9707c407736343…), `img_3a.ipynb` (c13ca90c0420e7d3…). The explanation functions are the
pilot's, except that a deterministic method is not recomputed for the second mode. The pilot's code is kept as
`img_robust_pilot.py` (68379f75254fe2c7…). Recomputed V1–V4 from the saved pilot attributions match the Kaggle values (1e-14).
Local tests with synthetic data passed; the 3a code path has not run on Kaggle.

## Post-run record (2026-11-30)
3a ran in two batches (ERROR_LOG #46); results in `IMG_RESULTS.md`. The protocol did not anticipate all-zero explanations. Their
counts and the comparison on images defined for both predictors were added after seeing the results (ERROR_LOG #45).
