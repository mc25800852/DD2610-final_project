# ReCalX paper-only reproduction — implementation spec (revision 1)

Revision history
- r0: main paper only (appendix missing).
- r1 (this): updated with the official NeurIPS supplementary PDF `recalx_app_final.pdf` (16 pp.: App. A proofs,
  B experimental details, C additional results, D compute cost, own reference list).
- r2: dataset identities set by project decision (OpenML 44120 v12, 44089 v2) and verified. Evaluation now uses
  unique test cases only. Accessed: OpenML metadata API and ARFF data files only.
- r3: controlled grid design (§7); train-split standardisation as the primary deviation, raw as diagnostic;
  bin-reporting rules; design frozen with code hashes.

Allowed sources: main paper (arXiv:2511.10439v1, cited "P p.N") and appendix (cited "App p.N", section).
Not accessed: ref [51]/App-[20] (Popordanoska et al. 2024), App-[28] (Zhang et al. 2020), any repository.
The code URL on P p.6 has not been followed.

Labels: **A** = explicit in the source (cited) · **B** = necessary assumption · **C** = project-specific choice ·
**X** = inconsistency between sources (both statements recorded, resolution proposed) · **?** = open / blocking

---

## 1. Data
| Item | Label | Detail |
|---|---|---|
| Source | A (App B.1, p.5) | "All tabular datasets are downloaded from [7]" = Grinsztajn, Oyallon, Varoquaux 2022 (App ref [7]); P cites [23] (same paper) and [22] (Gorishniy et al. 2021) |
| Dataset names | A (P Table 1; App Table 1, p.8) | Electricity, Covertype, Credit, Pol, Default-Credit, Higgs, House16H, California, MagicTelescope, Diabetes130US |
| Credit ≠ Default-Credit | A (App Table 1) | listed as two separate rows with different numbers, so they are distinct datasets |
| Exact version / file / ID / benchmark variant | **? in paper → C (project decision, r2)** | Not stated by the paper or appendix. The group traced provenance through the cited benchmark: **Electricity = OpenML 44120 v12** (numerical-only classification variant, 38,474 × 7, target `class` {DOWN, UP}); **Credit = OpenML 44089 v2** (benchmark-processed Give Me Some Credit, 16,714 × 10, target `SeriousDlqin2yrs`). The benchmark also has a categorical Electricity variant (44156, 8 features), and the paper does not say which variant was used, so 44120 is **our choice, not a confirmed author detail**. Original Kaggle Credit data and other credit datasets are not used |
| Verification (r2) | done 2026-11-21 | OpenML API metadata: name, version, default target and md5 match for both. Downloaded ARFF md5 matches (electricity b93422d4…, credit da006838…). Parsed shapes are (38474, 7) and (16714, 10), all features numeric, no missing values. Classes are balanced: 19237/19237 and 8357/8357 |
| Feature scales (r2 note) | A-consequence | Electricity features lie in [0,1]. Credit features are unscaled (e.g. MonthlyIncome up to 250,000). The paper states no preprocessing, so none is applied; this is a known training risk for Credit |
| Partition sizes, split seed 0 (r2) | measured | Electricity: train 23,084 / model_sel 1,924 / cal_pool 1,924 / test 11,542. Credit: 10,028 / 836 / 836 / **5,014** |
| Preprocessing | A (App B.1) | "utilized without any further preprocessing", so no scaling or encoding by the authors |
| Feature standardisation | **C — DEVIATION (r3)** | App B.1 says no further preprocessing. **Primary experiment:** z-score per feature, with mean and std fitted on the **train partition only** and the same transform applied to model-selection, calibration and test data. Constant features (std = 0) are divided by 1. The perturbation baseline is the train mean in transformed space (= 0). This mean replacement is equivalent to raw-space mean replacement on the input side, though the trained model differs. **Diagnostic:** the raw-feature grid is kept. We do **not** claim the authors standardised, and matching their approximate test loss (Fig. 4) with our validation loss does not establish reproduction (ERROR_LOG #12–13) |
| Splits | A (App B.1) | train/val/test = 60/10/30 |
| Stratification, split seed | B | stratified by class; fixed data-split seed (0), independent of the classifier seed |
| Model-selection vs calibration | **C** (deviation) | The paper uses "validation" both for early stopping (B.1) and for calibration (B.2/B.3). The project requires disjoint partitions, so the 10 % validation split is divided stratified 50/50 into `model_sel` (early stopping) and `cal_pool` (calibration draws) |
| Number of classes | B | inferred from labels (both datasets expected to be binary; the loader does not assume it) |

## 2. Classifier
| Item | Label | Detail |
|---|---|---|
| Architecture | A (App B.1) | MLP "based on the architecture proposed in [6]" (Gorishniy); 3 hidden layers, width 64, ReLU, dropout 0.2 |
| Layer order | B | [Linear → ReLU → Dropout] × 3 → Linear(64, K) |
| Optimiser | A (App B.1) | Adam, lr 1e-3, ≤30 epochs, early stopping patience 5 on validation loss |
| Batch size, weight decay, init | B | batch 256, no weight decay, PyTorch default initialisation |
| Checkpoint kept | B | weights of the epoch with lowest model-selection loss |
| Loss | B | cross-entropy (implied by P p.4 "models are typically optimized for the cross-entropy") |
| Training seeds | C | 0 (pilot); later 0/1/2 |

## 3. Perturbation
| Item | Label | Detail |
|---|---|---|
| π(x,S) | A (P p.3) | features in S kept, complement replaced |
| Baseline | A (App B.3, B.4) | "fixed baseline replacement with the feature mean in the training dataset" |
| Severity | A (P p.5; App B.2) | λ(S) = (d − \|S\|)/d |
| Bins | A (App B.2) | B = 10, 𝔅_b = [(b−1)/B, b/B], b = 1..B |
| Bin boundaries | **X / B** | App B.2 defines *closed* intervals, so boundary values (e.g. λ = 0.1) belong to two bins. Resolution: zero-indexed b = min(⌊k·B/d⌋, B−1), computed in exact integer arithmetic on the perturbed-feature count k. λ = 0 → bin 1, λ = 1 → bin B, each interior boundary → the upper bin. This matches the plotted levels 0.0…0.9 (P Figs 1–3) as left bin edges, but that match is an inference |
| Sampling S within a bin | A + B | Alg. 1 line 6: "Sample S with λ(S) ∈ 𝔅_b" (App p.6). Distribution unspecified. Assumed: k uniform over the admissible counts of the bin, then S uniform among subsets of that size |
| Empty bins | **B (material)** | For small d some bins contain no achievable λ = k/d (e.g. d = 7: bins [0.3,0.4) and [0.6,0.7) are empty under the rule above). These bins get no temperature (stored as T = 1 and flagged). They are unreachable at inference for the same d, so this does not change predictions, but AVG/MAX are computed over non-empty bins only |
| Severity source | C | always from the explicit mask / count, never inferred from feature values |

## 4. Calibration
| Item | Label | Detail |
|---|---|---|
| ReCalX objective | A (P p.5; App Alg. 1) | per bin, T_b = argmin_{T>0} Σ CE(f(π(x_i,S); T), y_i) over sampled perturbations |
| Optimiser | A (App Alg. 1 l.10; B.3) | L-BFGS |
| Initialisation | A (Alg. 1 l.1) | T_b = 1 |
| Positivity | B | T = exp(τ), τ optimised unconstrained (Alg. 1 only says T_b > 0) |
| Loss scaling | B | mean instead of sum CE (same argmin) |
| L-BFGS settings | B | float64, strong-Wolfe line search, max_iter 200, lr 1 |
| Cases × copies | **X** | **P p.6:** "200 random validation samples … 10 perturbed instances per … level … 2000 samples per bin". **App B.3 p.6:** "200 distinct data instances with M=5 … total recalibration set of 1000 per bin". Resolution: M is configurable. Default M = 5 (App B.3 is the section that describes the experimental procedure in detail and also matches its 1000-per-bin TS count). M = 10 is run as a recorded sensitivity variant. **Your decision is needed if the comparison is expected to use one specific value.** |
| Temperature scaling (TS) baseline | A (App B.3) | single T, L-BFGS, CE on **1000 unperturbed** validation samples, following [8] (Guo et al.); the authors "relied on the implementation provided by [28]" |
| TS implementation | C | own implementation (same optimiser code as ReCalX); App-[28]'s implementation not used |
| TS sample count | **C** (deviation) | fitted on the same N calibration cases as ReCalX (clean versions), so the comparison is budget-matched. The paper's TS used 1000 samples. A "TS-1000" variant can be added if the cal pool is large enough |
| Pooled perturbed TS | C | project condition 3: one T fitted on the union of ReCalX's perturbed calibration samples (identical inputs) |
| Classifier frozen | A (implied, post-hoc) + C | logits cached under `torch.no_grad()`, parameter hash checked |

## 5. Evaluation
| Item | Label | Detail |
|---|---|---|
| Paper metric | A (P p.3, 6; App B.3) | CE_KL(f) = E[D_KL(P_{Y\|f(X)} ‖ f(X))], estimated with "the dedicated estimator provided by [20]" |
| Estimator faithful? | **? → NOT REPRODUCED** | Neither source gives the estimator's formula, kernel, bandwidth or bias correction. Reading [20] is not authorised, so the paper's CE_KL is **not faithfully reproduced** in this track |
| Aggregation | A (P Table 1) | AVG and MAX over perturbation levels (bins) |
| Eval size | **X → C (revised r2)** | **P p.6:** "at least 5000 unseen samples from each dataset". **App B.3:** "at least 6000 samples of the test set for each tabular dataset", per bin. Resolution (project decision): every **unique** held-out test case gets one mask per bin, with no duplication, and the actual count is reported. Electricity: 11,542 per bin (meets both statements). Credit: 5,014 per bin, which meets the main-text figure but is **below the appendix's 6,000**; recorded as a deviation |
| Bin structure for the chosen d (r2) | derived | d = 7 (Electricity): each non-empty bin holds exactly one count k: bins 0,1,2,4,5,7,8,9 ↔ k = 0,1,2,3,4,5,6,7; bins 3 and 6 are empty. d = 10 (Credit): bin b ↔ k = b for b ≤ 8, and bin 9 holds k ∈ {9, 10} |
| Supplementary metrics | C | NLL; Brier = mean over samples of Σ_k (p_k − 1[y=k])², range [0,2]; ECE = top-label, 15 equal-width confidence bins on [0,1], bin index ⌊conf·15⌋ clipped to 14, Σ_m (n_m/N)\|acc_m − conf_m\|. Reported per bin and as AVG/MAX over non-empty bins. **None of them is equivalent to CE_KL** |
| Paper targets (MLP, AVG/MAX CE_KL) | A (P Table 1 = App Table 1) | Electricity: uncal 0.0423/0.1534, TS 0.0452/0.1664, ReCalX 0.0097/0.0163. Credit: uncal 0.2127/0.4763, TS 0.2638/0.5961, ReCalX 0.0355/0.0533. Not directly comparable to the supplementary metrics |

## 6. Explanation interface (for the group's evaluation)
| Item | Label | Detail |
|---|---|---|
| Shapley values | A (P p.8; App B.4) | SHAP library implementation, mean baseline, global importance = mean over 1000 *training* samples |
| Remove-and-retrain | A (App B.4) | top-5 features removed one by one, retrain from scratch with seeds 0, 123, 456, same training recipe, test CE averaged over seeds |
| LIME | A (App C.8) | also used for R&R |
| Interface | C | `CalibratedPredictor.predict_proba(X, keep_mask)`: applies mean replacement, computes k from the mask, applies T_{bin(k)}, counts model queries. Methods: `uncalibrated`, `ts_clean`, `ts_pooled`, `recalx` |
| SHAP compatibility | **? (for the explanation lead)** | SHAP's KernelExplainer passes already-perturbed rows, not masks. The interface therefore also offers `predict_proba_from_perturbed(X_pert, X_orig)`, which recovers the mask by comparing to the original row. Callers should prefer explicit masks |

## 7. Controlled experiment design (r3, fixed 2026-11-21 before any grid run on Kaggle)
| Item | Label | Detail |
|---|---|---|
| Grid | C | {electricity, credit} × train seeds {0,1,2} × budgets {50,200,500} × draws {0,1,2} × M {5 primary, 10 secondary}; 4 conditions → 108 calibration cells |
| Calibration draws | C | stratified; **nested** within a draw (50 within 200 within 500), so the budget comparison is paired; identical across seeds and methods |
| Masks | C | calibration masks depend only on (dataset, draw, budget, M); evaluation masks only on the dataset, with one mask per unique test case per bin |
| Unit of replication | C | one (train seed, draw) run = 9 runs per (dataset, budget, M). Bins, masks and perturbed copies are never counted as runs |
| Reported | C | per-bin metrics; AVG/MAX over non-empty bins; clean-test metrics; paired differences ReCalX − baseline per matched run (mean, sd, min, max, count of runs where ReCalX is lower; no p-values); variance split into between-seed SD of seed means vs mean within-seed SD across draws; temperatures by bin |
| Caveat | C | MAX-over-bins NLL for ReCalX is dominated by the full-perturbation bin (constant input → uniform prediction → ln 2) |
| Disclosure | — | The design was written after the Electricity pilot (seed 0, one draw) had been seen. No design choice was changed because of pilot test outcomes. Standardisation (§1, ERROR_LOG #12) was investigated on **model-selection loss only** |
| Primary / diagnostic | C | PRIMARY = standardised grid; DIAGNOSTIC = raw-feature grid (same seeds and design) |
| Severity bins in results | C | **All non-empty bins in the main results.** An analysis excluding the last bin (λ ≥ 0.9) is produced only as files prefixed `SUPP_`, labelled supplementary |
| Worst-bin NLL interpretation | — | NLL mixes calibration and predictive information. Under complete perturbation the input carries no label information, so NLL cannot fall below the entropy of the test class distribution (ln 2 for balanced classes). Worst-bin NLL therefore largely reflects information loss and is not a pure calibration-error metric. `last_bin_inspection.csv` reports inputs, class proportions and fitted probabilities for that bin |
| Test-set status | — | The test split was used in exploratory local runs (raw grid in full; standardised quick configuration). The Kaggle run is **not an untouched evaluation** |
| **Design freeze** | — | Frozen 2026-11-21. Code SHA-256 prefixes at freeze: recalx_core.py 41cdb5eb9cee26a6, checks.py 083bb81dd441ccc3, run_pilot.py df910d42c4dbaac9, run_grid.py 08e8df404a16adde, analyze_grid.py c3d158803bbe4919, diagnose_training.py 1ef63f643bc7d02c, grid.ipynb 56add3f81b103995. No further tuning on test outcomes |

## Open items / blockers
0. ~~Standardisation decision~~ decided 2026-11-21: standardised = primary, raw = diagnostic.
1. ~~Dataset identity~~ resolved in r2 by project decision (see §1); author confirmation remains unavailable.
2. **CE_KL estimator:** not reproducible from the allowed sources. The track continues with NLL/Brier/ECE, labelled as supplementary.
3. **M = 5 vs M = 10 (X):** default M = 5; decide if needed.
4. Sampling distribution of S within a bin, and boundary handling: assumed as above.
5. Batch size and dropout placement: assumed.
