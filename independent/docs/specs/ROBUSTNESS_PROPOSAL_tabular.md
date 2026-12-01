# Proposal: tabular explanation-robustness experiment (NOT RUN; for approval)

Status: proposal only, 2026-11-22. Nothing here has been implemented or run. This is a **tabular adaptation** of the paper's
explanation-robustness experiment (main text §5 "Explanation Robustness", Table 3, App B.5). It is **not a direct
reproduction of Table 3**, which uses ImageNet classifiers, image explanation methods (Captum LIME, KernelSHAP, Feature
Ablation, 200 SLIC segments), blur and zero-baseline perturbations, and the Quantus implementation of the metrics.

## 1. What the paper specifies (App B.5, verified on the page image)
- Metrics: S_AVG = E_ε [ ‖φ(x) − φ(x+ε)‖²₂ ] and S_MAX = max_ε ‖φ(x) − φ(x+ε)‖²₂.
  Squared Euclidean (ℓ2) norm of the difference between explanation vectors; no normalisation by dimension or by ‖φ(x)‖ is
  stated; the expectation is over the sampled ε and the max is over the sampled ε.
- ε: 50 "tiny uniformly distributed corruptions" ε ~ U[−0.1, 0.1] (per-element reading; the paper does not state the input scale of
  the images or whether the draw is per pixel).
- Each metric averaged over 200 random samples of held-out data not used for recalibration.
- Methods: LIME, KernelSHAP, Feature Ablation (Captum defaults); metrics via Quantus.
- The paper's claim (main text): ReCalX improves both metrics for all models, methods and both perturbation types.
- **Not specified:** input scaling, how ε is applied (per pixel?), whether φ is for the predicted class, Quantus internals
  (normalisation or aggregation options, which we cannot inspect under the isolation rule).

## 2. Adaptation (our choices; all labelled)
| # | Item | Proposal | Label |
|---|---|---|---|
| R1 | Explainer(s) | Shapley values (primary) and Feature Ablation (secondary; φ_j = v(all) − v(all but j)). No LIME (kernel/surrogate choices are not in the paper). Both use the training-mean baseline | A / D |
| R2 | Explained output | probability of the **target class**, fixed per original sample x as the uncalibrated model's predicted class on x. The same target is used for x and **all** of its 50 neighbours and both predictors; it is never recomputed on x+ε | A1 extended |
| R3 | Predictors | uncalibrated vs ReCalX (frozen r2 base models, budget 200, draw 0, M 5) | P |
| R4 | Samples | 200 random cases from the test partition (features only, labels unused), seeded; same cases for both predictors and all base seeds | P-like, A |
| R5 | Neighbourhood | 50 ε per sample, drawn once and shared by both predictors and all base seeds | P + required |
| R6 | Shapley computation | primary: **exact** Shapley (d = 7: 128 coalitions; d = 10: 1,024). No Monte Carlo noise enters the sensitivity. Secondary: permutation sampling with P as fixed in r2, with the **same permutations for x and every x+ε and for both predictors** (common random numbers) | A |
| R7 | Metrics | S_AVG, S_MAX exactly as above (squared ℓ2, no normalisation), averaged over the 200 samples. Plus **labelled additions**: (a) relative versions S/‖φ(x)‖² (b) the noise floor with ε = 0 but independent permutations (secondary sampled method only) | paper + additions |
| R8 | Prediction change | per sample, the fraction of the 50 neighbours whose predicted class differs from the target is recorded for both predictors (equal under ReCalX, since argmax is preserved; checked). Sensitivity is reported on all neighbours (primary) and on neighbourhoods with no class change (secondary) | required |

**Why R7 needs the relative version.** ReCalX raises temperatures, which flattens probabilities and shrinks |φ|
(r1: mean |φ| of the top feature 0.224 uncalibrated vs 0.149 ReCalX). A raw squared difference falls simply because φ is
smaller. The paper's raw metric is reported as the primary comparison, but a drop in raw S that disappears in the relative
version is a scale effect and will be reported as such.

## 3. Feature-by-feature perturbation policy
Observations are from the **train partition** (raw features, before standardisation; Electricity N = 23,084, Credit N = 10,028).
"Meaning" is inferred from the feature names and observed values, not from the paper, and is an assumption.

**Noise form.** ε_j ~ U[−s·σ_j, +s·σ_j] added in the raw feature space, then standardised with the train statistics (the
model's input space). σ_j is the robust scale IQR/1.349 of the train partition. Raw SD is not used because Credit has
outlier-inflated SDs (RevolvingUtilization SD 235 vs median 0.45; DebtRatio SD 884 vs median 0.32; delinquency counts SD 7.4
from the codes 96/98). Primary s = 0.1 (the literal analogue of the paper's half-width 0.1 on a unit scale; an analogy, not an
equivalence). Dose-response with s = 0.05 and s = 0.2 are declared in advance and reported as separate curves, not selected.
**Integer-valued features:** the continuous ε is rounded to the nearest integer. **Range:** clipped to [train min, train max],
or to ≥ 0 only for unbounded non-negative features; the clip share is recorded.

### Electricity (7 numeric features; all observed in [0, 1])
| Feature | Meaning (assumed) / observed type | Perturb? | Primary half-width at s = 0.1 (raw units) | Range / constraint | Notes |
|---|---|---|---|---|---|
| date | normalised calendar-day index; 933 distinct values | **No (fixed)** | would be ±0.063 ≈ 6% of the whole time span | — | a time index: a "tiny" change is not defined; the robust scale gives months, not a small change |
| period | half-hour-of-day index; 48 distinct values k/47; **cyclic** (47/47 is adjacent to 0) | **No (fixed)** | would be ±0.036 ≈ 1.7 steps | — | any shift must wrap around; fixed in the primary run. Optional variant: ±1 step with wrap-around (not proposed for the first run) |
| nswprice | normalised NSW price; continuous, right-skewed | Yes | ±0.0029 | clip to [0, 1] (observed train range) | |
| nswdemand | normalised NSW demand; continuous | Yes | ±0.0164 | clip [0, 1] | |
| vicprice | normalised VIC price; continuous, very skewed (median 0.0035) | Yes | ±8.2e-5 | clip [0, 1] | |
| vicdemand | normalised VIC demand | Yes | ±0.0071 | clip [0, 1] | |
| transfer | normalised inter-state transfer | Yes | ±0.0137 | clip [0, 1] | |

### Credit (10 features)
| Feature | Meaning (assumed) / observed type | Perturb? | Half-width at s = 0.1 | Range / constraint | Notes |
|---|---|---|---|---|---|
| RevolvingUtilizationOfUnsecuredLines | utilisation ratio; nominally [0, 1] but observed up to 22,000 | Yes | ±0.0625 | clip ≥ 0; no upper clip | the extreme values are unbounded data points, not a valid ratio |
| age | integer years, 21–98 | Yes | ±1.48 → rounded: ε ≠ 0 in 66% of draws, magnitude 1 or 2 | integer; clip [21, 98] | |
| NumberOfTime30-59DaysPastDueNotWorse | count, 0–98; **sentinel codes 96 and 98 observed** | **No (fixed)** | would round to 0 | — | a ±1 change in a delinquency count is not "tiny"; sentinel rows must never be shifted |
| DebtRatio | ratio, observed up to 61,000 | Yes | ±0.028 | clip ≥ 0 | |
| MonthlyIncome | integer currency units, 0–250,000 | Yes | ±332 → rounded | integer; clip ≥ 0 | 0 may be a missing-value code; rows with 0 are fixed (flag, to be confirmed) |
| NumberOfOpenCreditLinesAndLoans | count, 0–57 | Allowed but **inert** at s ≤ 0.1 (half-width 0.46 rounds to 0) | ±0.46 | integer, clip ≥ 0 | becomes active at s = 0.2 (ε ≠ 0 in 46% of draws) |
| NumberOfTimes90DaysLate | count; sentinel 96, 98 observed; IQR 0 | **No (fixed)** | 0 | — | as above |
| NumberRealEstateLoansOrLines | count 0–25 | Inert at s ≤ 0.2 (rounds to 0) → effectively fixed | ±0.15 | — | |
| NumberOfTime60-89DaysPastDueNotWorse | count; sentinel 96, 98; IQR 0 | **No (fixed)** | 0 | — | |
| NumberOfDependents | integer 0–8 | Inert at s ≤ 0.2 → effectively fixed | ±0.15 | — | household composition; a unit change is not tiny |

So at the primary s = 0.1 about 5 of 7 Electricity features and 4 of 10 Credit features actually change. The explanation still
depends on the fixed features through the model, so this measures local stability to **small changes of the
continuous/ordinal inputs**, not stability to all possible changes.

### Constraints between features
None are enforced (no ground truth for relations such as the NSW/VIC price and demand pairing). Instead, a **plausibility
gate before any explanation is run**: the 1-nearest-neighbour distance (standardised space, train partition as reference) of
every perturbed point is compared with the same distance for real held-out points; if more than 5% of perturbed points exceed
the real points' 99th percentile (threshold fixed here, before looking at any values), the policy is revised and the revision
is documented.

## 4. Randomness
- Noise: seeded by (dataset OpenML id, sample, draw index); identical across predictors and base seeds.
- Shapley permutations (secondary sampled method only): seeded by (dataset id, sample); one permutation set per sample, reused for x and all 50 neighbours and for both predictors.
- Exact Shapley and Feature Ablation have no explanation randomness.

## 5. Base models and cost
Frozen r2 base models (3 seeds × 2 datasets) with ReCalX (200, 0, 5). Exact Shapley: Electricity 128 × 51 × 200 ≈ 1.3 M forward
passes per base model and scale; Credit 1,024 × 51 × 200 ≈ 10.4 M. A few minutes of CPU in total, no GPU.

## 6. Reporting
Per base seed and scale s: S_AVG, S_MAX (raw and relative) for both predictors, their paired difference ReCalX − uncalibrated
over the 200 samples with the spread across samples, the prediction-change rate, the share of neighbours that were clipped or
rounded to zero, and the plausibility-gate result. Negative or null results are reported as found. The test partition is used
for features only; the use is added to `TEST_SET_HISTORY.md` when the experiment runs.

## 7. Questions for you before anything is implemented
1. Primary Shapley: exact (cleaner) or the sampled estimator (closer to r1 and to the paper's sampling-based tools)?
2. Fix `date` and `period` in the primary run? (Proposed: yes.)
3. Primary s = 0.1 with s = 0.05 and 0.2 as declared dose-response: acceptable?
4. Credit: treat MonthlyIncome = 0 as missing-coded and leave those rows fixed?
5. Include Feature Ablation as a secondary explainer?
6. 5% / 99th-percentile plausibility rule: acceptable?
