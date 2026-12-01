# Paper-only ReCalX track — factual results summary (Kaggle grid, 2026-11-21)

Scope: independent reimplementation from the main paper and appendix only. Raw outputs are in `results/kaggle_grid_primary_std/`
(PRIMARY), `results/kaggle_grid_raw_diag/` (DIAGNOSTIC) and `results/kaggle_train_diagnostics/`.

**Read first**
- **Update 2026-11-29:** CE_KL was estimated post-hoc with the paper's cited estimator, see `CEKL_RESULTS.md`. Statements below that it is not reproduced describe the state before that date.
- Metrics are NLL, Brier and ECE15 (supplementary). **The paper's CE_KL estimator is not reproduced**, so no number here is directly comparable to the paper's Tables 1 and 2.
- PRIMARY uses train-split standardisation, a **deviation** from App B.1 (ERROR_LOG #12–13).
- The test split had already been used in exploratory runs, so this is **not an untouched evaluation**.
- Unit of replication: 9 runs = 3 training seeds × 3 calibration draws per (dataset, budget, M). No p-values are computed.
- Calibration results alone say nothing about explanation quality. Explanation evaluation has not been run.
- **Metric meanings and two corrections are in the last section (added 2026-11-22; the frozen v1 archive keeps the original text).**

## Run integrity
- Kaggle CPU (no GPU). The primary grid took 187 s and the raw diagnostic grid 144 s.
- Checks passed: 494/494 in each grid. They establish internal consistency, not reproduction validity.
- Provenance verified: OpenML 44120 v12 and 44089 v2, md5 matching. Test cases per bin: Electricity 11,542, Credit 5,014.
- Training (primary): every seed trained the full 30 epochs. Best model-selection CE: Electricity 0.445–0.449, Credit 0.516–0.518.
- Code version: the run includes outputs that only the r3 code produces (`train_repeat_check` timing stage, `SUPP_*` files), consistent with the frozen code. `run_meta.json` does not store code hashes, so an exact hash match cannot be verified (limitation).

## Primary results, M = 5 (mean over 9 runs; AVG/MAX over all non-empty bins)
| Dataset | Budget | Method | NLL avg | NLL max | ECE15 avg | ECE15 max | clean NLL |
|---|---|---|---|---|---|---|---|
| Electricity | 50 | uncalibrated | 0.641 | 0.792 | 0.093 | 0.205 | **0.462** |
| | | TS clean | 0.701 | 0.894 | 0.138 | 0.266 | 0.482 |
| | | TS pooled | 0.619 | 0.734 | 0.066 | 0.137 | 0.483 |
| | | ReCalX | **0.611** | **0.693** | **0.033** | **0.056** | 0.482 |
| Electricity | 500 | uncalibrated | 0.641 | 0.792 | 0.093 | 0.205 | **0.462** |
| | | TS clean | 0.648 | 0.805 | 0.101 | 0.215 | 0.462 |
| | | TS pooled | 0.618 | 0.731 | 0.064 | 0.132 | 0.485 |
| | | ReCalX | **0.606** | **0.693** | **0.023** | **0.040** | 0.462 |
| Credit | 50 | uncalibrated | 0.792 | 1.206 | 0.185 | 0.401 | **0.511** |
| | | TS clean | 0.741 | 1.063 | 0.162 | 0.361 | 0.517 |
| | | TS pooled | 0.662 | 0.733 | 0.108 | 0.174 | 0.604 |
| | | ReCalX | **0.634** | **0.693** | **0.034** | **0.081** | 0.517 |
| Credit | 500 | uncalibrated | 0.792 | 1.206 | 0.185 | 0.401 | **0.511** |
| | | TS clean | 0.765 | 1.132 | 0.173 | 0.382 | 0.513 |
| | | TS pooled | 0.662 | 0.736 | 0.108 | 0.170 | 0.600 |
| | | ReCalX | **0.632** | **0.693** | **0.034** | **0.073** | 0.513 |

Budget 200 and M = 10 are in `analysis/summary.csv`. M = 10 vs M = 5 changes ReCalX's NLL avg by ≤ 0.002 and ECE avg by ≤ 0.008.

## Findings
1. **Perturbed inputs (paired, matched runs):** ReCalX had lower NLL avg and ECE15 max than every other condition in **9/9 runs** for every dataset × budget.
   - NLL avg reduction vs uncalibrated: Electricity −0.029 to −0.035; Credit −0.158 to −0.160.
   - Vs TS pooled: Electricity −0.008 to −0.013; Credit −0.029 to −0.030.
   - Vs TS clean: −0.04 to −0.13.
   - The qualitative pattern (clean TS doesn't fix, and sometimes worsens, perturbation miscalibration; per-bin temperatures do) matches the paper's claim. The magnitudes cannot be compared with the paper's CE_KL.
2. **Clean inputs (negative result):** the uncalibrated model had the lowest clean-test NLL in almost every run.
   - ReCalX's clean NLL (identical to TS clean, since bin 0 = λ = 0 only) was higher than uncalibrated by +0.0005 to +0.020 on average. The gap shrinks with budget (Electricity +0.020 at 50 → +0.0005 at 500).
   - TS pooled was clearly worse on clean data (Credit +0.09).
3. **Calibration budget:** ReCalX's NLL avg improves slightly from 50 to 500 cases (Electricity 0.611 → 0.606; Credit 0.634 → 0.632). Within-seed variation across draws shrinks with budget (Electricity SD 0.0047 → 0.0001). At budget 200–500, variation across training seeds is of similar size or larger.
4. **Worst-bin NLL is ln 2 for ReCalX in every run.** The last bin holds only uninformative inputs: for Electricity a single constant input (k = 7 of 7), for Credit k ∈ {9, 10}. Test and calibration classes are 0.5/0.5, so the CE-optimal recalibration is uniform.
   - Last-bin temperatures: Electricity 3.2–6.3×10⁴ (P = 0.500 exactly); Credit 69–264 (P ≈ 0.50–0.54).
   - This reflects information loss under complete perturbation and is not a calibration-error measurement.
   - Supplementary analysis excluding that bin (`SUPP_*`): ReCalX still had a lower NLL max than every other condition in 9/9 runs.
5. **Temperatures:**
   - ReCalX temperatures rise with severity: Electricity median about 0.65–0.92 in bin 0 to about 4–5 in bin 8; Credit about 1.1–1.2 to about 19–24 in bin 8.
   - TS pooled is about 1.6 (Electricity) and 3.7–3.9 (Credit). TS clean is 0.76–0.95 (Electricity) and 1.10–1.21 (Credit).
   - **One unstable fit out of 108:** Electricity, seed 2, budget 50, draw 2, M 5 has T = 3.9×10⁷ in bin 8 (k = 6 of 7). Test predictions there become uniform (NLL 0.693, still below uncalibrated 0.746). With the same seed and draw at budget 200, T = 6.4. This shows small-budget fragility; retained.
6. **Raw-feature diagnostic grid:**
   - The Credit MLP stays near the prior (best validation CE 0.689; early stop at 10–18 epochs), so calibration comparisons on raw Credit are uninformative (all methods have NLL avg about 0.692–0.693).
   - Raw Electricity shows the same ordering as the primary grid (ReCalX NLL avg 0.610 vs uncalibrated 0.628 at budget 200).
7. **Cross-platform:** a raw Credit seed stopped at epoch 10 on Kaggle vs 16 locally; ±1e-4-level differences elsewhere. Kaggle is the reference environment.

## Limitations
- CE_KL estimator not reproduced.
- Standardisation is a deviation from the paper's text.
- Dataset variant (44120) is a project decision, not confirmed by the authors.
- 3 seeds and 3 draws; no significance claims.
- The test split was reused after exploratory runs.
- Calibration improvement does not establish explanation improvement (not yet evaluated).
- Electricity training hits the 30-epoch cap without early stopping.

## Metric interpretation and corrections (added 2026-11-22; not in the frozen v1 archive)
- NLL, Brier and ECE15 measure different things and are reported together: NLL and Brier are proper scores that combine calibration and
  information; ECE15 is a binned top-label confidence-accuracy gap that ignores non-top classes, depends on the binning, and can be near
  zero for an uninformative predictor (the last bin, constant 0.5 predictions on balanced classes). ECE is not treated as more
  trustworthy than the proper scores and is not equivalent to CE_KL.
- **Correction:** the statement made in discussion that ReCalX's NLL advantage holds "partly by construction" overstated what is
  guaranteed. ReCalX minimises cross-entropy on the finite perturbed calibration sample; a lower **held-out** NLL is an empirical
  outcome (it could fail, for instance through an unstable small-sample fit; the one unstable fit we observed, in finding 5, still beat the uncalibrated model), not a guarantee. The observed 9/9 wins are evidence, and are not explained away.
- **Correction:** the statement that base-model variation is the main source of variability was not established. Which source
  (training seed, calibration draw, retraining seed, explanation sample) dominates is an empirical question; finding 3 reports only what was observed for calibration draws vs training seeds in the calibration grid.
- Only comparisons that need the paper's CE_KL estimator are unavailable; same-metric comparisons between our conditions remain meaningful.
