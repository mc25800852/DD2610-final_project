# Remove-and-retrain extension — protocol spec r1 (paper-only track, 2026-11-21)

**Status: FROZEN for the Electricity pilot.** A1, A2 and the 1/7 and 3/7 removal counts were approved by the user; r1 adds their clarifications. No protocol decision may change after retraining test results are inspected. Code: remove_retrain.py sha256 0545dc97dc4b7113…, rr_pilot.ipynb 0315cbcecfd9ab3d…, frozen base npz 6aab9174c9c662c6….

Sources: main paper §5 "Global Remove and Retrain Fidelity" (p. 8), App B.4, App C.8, and Def. 3.1 / Thm 3.4 for context.
No author code, no other reproduction, and none of the cited references ([11], [12], [19], [29]) were opened.
Code: `remove_retrain.py` (new), which reuses the frozen r3 modules unchanged (hashes re-verified: recalx_core 41cdb5eb…,
checks 083bb81d…, run_pilot df910d42…, run_grid 08e8df40…, grid.ipynb 56add3f8…).

Labels: **[P]** stated in the paper · **[Q]** our proposal's choice · **[A]** assumption (not in the paper) · **[D]** deviation from the paper.

## 1. What the paper specifies [P]
| Item | Paper text (paraphrased) | Where |
|---|---|---|
| Starting point | a fully trained model (MLP or ResNet) on the complete feature set | B.4 |
| Explainer | Shapley values, "based on the implementation provided by SHAP [19]" | B.4, §5 |
| Global ranking | average of local attributions over 1000 **training** samples | B.4 (§5 just says "1000 samples") |
| Perturbation | fixed-baseline replacement with the training-set feature mean | B.4, §5 |
| Predictors compared | uncalibrated vs ReCalX-calibrated | B.4 |
| Removal | top 5 features removed sequentially, one at a time, retraining after each removal | B.4 |
| Retraining | from scratch, seeds 0, 123, 456; ≤ 30 epochs, early stopping with patience 5 | B.4 |
| Metric | test-set cross-entropy, averaged over the three seeds; §5 reports "average loss increases", e.g. Electricity top-3: +33% (ReCalX) vs +24% (uncalibrated) | B.4, §5 |
| LIME variant | App C.8 / Fig. 4, not in scope here | C.8 |

**Not specified by the paper:** the explained output (class or loss); whether the averaging uses absolute or signed values; which SHAP explainer and sampling budget were used; the background/baseline details beyond "mean"; tie handling; whether the base classifier or the calibration set are reused; whether random or no-removal references were run; the early-stopping split; the number of base models; and the variance reporting.

## 2. Our proposal's choices [Q]
| Item | Choice |
|---|---|
| Removal levels | nominal top 20% and top 40%, **reported as 1/7 and 3/7 features removed** (actual 14.3% / 42.9%), not as exact percentages. This replaces B.4's sequential top-1…5 **[D]**. |
| Rounding | k = ⌊f·d + ½⌋ (round half up, exact rational arithmetic), clipped to [1, d−1]. Electricity d = 7 → **k = 1** (20%) and **k = 3** (40%). The k = 3 coincidence with §5's "top three" was not used to choose the rule. Alternatives: ceil → 2, 3; floor → 1, 2. |
| References | no-removal retraining (same retraining seeds) and matched-size random removal |
| Frozen base | Kaggle primary-grid Electricity model, base training seed 0 (standardised, `electricity_seed0_model.pt`, sha256 73a300ba…, param hash e36e1b2d…) |
| Frozen calibration | ReCalX from the grid, budget 200, draw 0, M 5. This mirrors App B.3's 200 instances × M = 5. T = [1.149, 1.334, 1.466, (1), 1.726, 1.827, (1), 2.904, 4.445, 6.34e4]; bins 3 and 6 are empty for d = 7. |
| Seeds | **base-classifier seed** = 0 (one model, frozen); **retraining seeds** = 0, 123, 456 (paper). The values overlap, but the roles are separate. |

## 3. Assumptions [A]
| # | Item | Choice and rationale |
|---|---|---|
| A1 (approved) | Explained output | For each original, unperturbed sample, the target class is fixed ONCE to the uncalibrated model's predicted class. It is kept for every coalition, both predictors and every estimator, and is **never recomputed after perturbation** (checked: target array is read-only, its hash is unchanged after all explanation runs, and it equals the clean ReCalX argmax). The share of coalitions whose perturbed argmax differs from the target is reported as a DIAG. Value = probability of the class the **uncalibrated** model predicts on the clean input. This is the same class under ReCalX, since argmax is preserved (checked), so both predictors explain the same output. Thm 3.4 speaks of explanations "with respect to model prediction f(x)". Not chosen: true-class probability, or the log-loss (SAGE-like, Def. 3.1). |
| A2 (approved; **documented assumption**) | Local → global | Global importance g_j = mean over the 1000 samples of \|φ_j(x)\|. Signed means are saved as a diagnostic. The paper says only "averaging". |
| A3 | Shapley estimator | Our own permutation-sampling estimator (no SHAP library): **P = 64** permutations per sample, i.e. 64 × 8 = 512 coalitions per sample. Efficiency holds exactly per permutation (checked). For d = 7, exact Shapley (128 coalitions) is computed as a **diagnostic only**, together with an independent Monte Carlo repeat (seed 5001). The primary ranking is the sampled one (seed 5000). **Estimator check before retraining:** on 200 training samples preselected from the 1000 (rng [6000, 44120], drawn before any Shapley value is computed), the 64-permutation estimates are compared with exact Shapley. Reported: max/mean abs error, RMSE, relative mean abs error, per-sample ranking match, global Kendall τ, top-1 and top-3 set agreement, plus the same against an independent MC repeat (`estimator_check.csv`). It is purely diagnostic: the estimator and P = 64 are fixed and no test outcome is used. Using our own estimator rather than SHAP's is a **[D]**. |
| A4 | Matched randomness | Same 1000 samples, same permutations and the same model queries for both predictors. They differ only in T(bin(k)), k = number of perturbed features. |
| A5 | Explanation samples | 1000 drawn uniformly without replacement from the train partition (rng [4000, 44120]). Checked to be disjoint from model_sel, cal_pool and test. |
| A6 | Ties | Exact ties are broken by the lower feature index. |
| A7 | Random reference | 5 distinct size-k subsets per k (rng [3000, 44120, k]). For k = 1 that is 5 of the 7 possible sets. A random set may coincide with a ranked set; it is kept. The random reference is the per-seed mean over its sets. |
| A8 | Removal mechanics | The column is **dropped**, and a new MLP with input dim d − k is trained. The model is never masked. The z-score stats of the retained columns are unchanged, which is equivalent to re-standardising on them. |
| A9 | Retraining | Same `train_mlp` as the base (3×64, dropout 0.2, Adam 1e-3, batch 256, ≤ 30 epochs, patience 5 on **model_sel** CE). Identical (feature set, seed) pairs are trained once and reused, e.g. when both rankings pick the same set. |
| A10 | Test metric | Mean test CE of the retrained (uncalibrated) model on all 11,542 unique test cases. Also accuracy. |
| A11 | Reported effect | Per retraining seed: Δ = CE(condition) − CE(no removal, same seed), plus a relative %. Also ReCalX − uncalibrated per seed. Mean, SD (ddof 1), min/max, and the count of seeds with a positive difference. No p-values (n = 3). |

## 4. Separation of data roles
| Partition | Used for |
|---|---|
| train (23,084) | base model (already frozen); 1000 explanation samples → rankings; retraining |
| model_sel (1,924) | early stopping only (base and retraining) |
| cal_pool (1,924) | the frozen ReCalX fit only (200 cases) |
| test (11,542) | **only** stage 5: CE/accuracy of the retrained models, after all rankings, sets and trainings are fixed |

The test split was already used by the calibration grid, so this is not an untouched split. No retraining test result has been looked at before this protocol was frozen (r0).

## 5. Checks
- **Blocking:**
  - frozen param hash and config
  - recomputed baseline = frozen baseline
  - ReCalX refit by the grid recipe reproduces T (bins 0–8, rel < 1e-4)
  - T finite and > 0
  - explanation samples ⊂ train
  - argmax unchanged by ReCalX at every coalition
  - Shapley efficiency (< 1e-8) for both predictors
  - removal sizes follow the rounding rule
  - input dim = retained count
  - retraining repeatable under a fixed seed
- **Diagnostic (DIAG, non-blocking):**
  - sampled-vs-exact max error
  - top-k agreement with the exact ranking and the MC repeat
  - last-bin T refit
  - the no-removal seed-0 retrain reproduces the base model

Verified locally on Electricity (no test access): param hash ✓, baseline diff 0, T refit max rel 4.2e-10. The synthetic smoke test passed 20/20 (`exploratory/rr_synthetic_smoke/`, SYNTHETIC data).

## 6. Cost and timing
Timing stages are recorded separately in `timings.csv`: data+frozen base; **explanation_primary**; **explanation_diagnostics**; **retraining**; test_eval; total. Per-training seconds are in `retrain_results.csv`.

Electricity training takes about 8 s on Kaggle CPU. The plan has at most 1 + 2·2 + 2·5 = 15 feature sets × 3 seeds = 45 trainings, fewer after deduplication. Total about 7–10 min CPU including Shapley (about 0.5 M + 0.13 M exact + 0.5 M repeat forward passes, a few seconds).

## 7. Outputs (`rr_out/`)
- `estimator_check.csv`
- `global_importance.csv` (all sources, mean |φ|, signed mean labelled DIAG, rank, aggregation label)
- `local_attributions.npz`
- `selected_sets.csv`
- `retrain_results.csv` (per condition × seed: epochs, model-sel CE, test CE/acc, train seconds)
- `paired_differences.csv`
- `checks.csv`
- `timings.csv`
- `run_meta.json`, which now includes **code sha256** (fixes the r3 limitation)

## 8. Scope limits
- One base model: base-model variation is not captured.
- Electricity only; MLP only; Shapley only (no LIME, no ResNet).
- Standardisation and dataset version as in the primary grid **[D]**.
- k ∈ {1, 3} rather than the sequential 1…5 **[D]**.
- No CE_KL.
- Results test only whether ReCalX rankings pick features whose removal hurts more. They do not verify Thm 3.2 / 3.4.
