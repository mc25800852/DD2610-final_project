# CE_KL estimator: protocol r0 (paper-only track, 2026-11-29)

## 0. Expansion of the allowed sources
- **Authorised by the user on 2026-11-29** ("同意阅读参考文献"): one methods paper, the estimator reference of the ReCalX paper
  (main ref [51] = appendix ref [20]): Popordanoska, Gruber, Tiulpin, Buettner, Blaschko, *Consistent and asymptotically
  unbiased estimation of proper calibration errors*, AISTATS 2024.
- **Version read:** the arXiv preprint 2312.08589 (HTML rendering at ar5iv.labs.arxiv.org). The published PMLR version was **not**
  compared with it.
- **Not accessed:** any code repository, library implementation of the estimator, further references of that paper, or ReCalX code.
  (The preprint says its code would be released; no link was followed.)
- Everything before this date was produced without this source (frozen v1 archive).

## 1. Status of the analysis
**Post-hoc.** It was designed after our NLL results, after the NLL-difference comparison, and after reading the paper's Table 1
values. All estimator settings below are fixed **before** any estimator value is computed on real data. Settings may be revised only
because of synthetic-data tests (section 4), with the revision recorded, and never because of real-data values or agreement with the paper.

## 2. What the methods paper specifies [M]
| Item | Specification |
|---|---|
| Target | CE_KL(g) = E[ KL( E[Y\|g(X)] ‖ g(X) ) ] (Eq. 6) |
| Conditional expectation | kernel ratio Σ_j k(g_h, g_j) y_j / Σ_j k(g_h, g_j) (Eq. 9); leave-one-out j ≠ h (Eq. 13, App. D) |
| Kernel | Dirichlet density evaluated at g_h with α_j = g_j / h + 1 (Eq. 10, 37) |
| Direct estimator | (1/n) Σ_h ⟨Ê_h, log(Ê_h / g_h)⟩ (Eq. 8) |
| Via-risk estimator | NLL − (1/n) Σ_h H(Ê_h) (Eq. 12 with 13); the paper reports the direct one performs empirically better |
| Bandwidth | leave-one-out maximum likelihood **and visual inspection**; typical 1e-4 to 1e-2 (0.02 in one experiment) |
| Multi-class | experiments use class-wise (one-vs-rest) values |

## 3. Our settings (not given by the ReCalX paper)
| # | Setting | Choice | Label |
|---|---|---|---|
| E1 | Estimator | primary: direct (Eq. 8), leave-one-out; secondary: via risk (Eq. 12) | A |
| E2 | Binary case | both datasets have K = 2; canonical = mean class-wise value | derived |
| E3 | Bandwidth | per evaluation set (dataset, seed, method, draw, bin): maximise Σ_h log[ 1/(n−1) Σ_{j≠h} k(g_h, g_j) ] over 10 log-spaced values from 1e-4 to 1e-1. **No visual inspection** | A / D |
| E4 | Bandwidth sensitivity | fixed h ∈ {1e-3, 1e-2, 2e-2}, same h for all methods | declared |
| E5 | Numerics | probabilities clipped to [1e-12, 1 − 1e-12]; natural log; float64 | A |
| E6 | Evaluation sets | the grid's saved test logits and masks: all unique test cases, one perturbation per case and bin (Electricity 11,542, Credit 5,014 per bin) | as grid |
| E7 | Aggregation | AVG = unweighted mean over non-empty bins; MAX = largest non-empty bin | A |
| E8 | Configuration | calibration budget 200, M = 5 (App. B.3), training seeds 0,1,2 × draws 0,1,2; uncalibrated, TS clean, TS pooled, ReCalX. TS clean uses the 200 budget-matched cases (paper: 1,000) | D |

## 4. Synthetic validation (before real data)
Binary predictors with known truth: (S1) the paper-style construction (uniform p, temperature 0.9, labels, then temperature 0.6);
(S2) perfectly calibrated; (S3) predictions concentrated near 0.5; (S4) tied predictions (48 distinct values); (S5) constant 0.5.
n ∈ {5,014, 11,542}, 5 repeats. **Acceptance (declared now):** mean absolute error of the primary estimator ≤ max(10% of the truth, 0.005)
in every case. A failed case is reported; any change of settings that follows is recorded here as a new revision before real data.

## 5. Checks on real data
Recomputed NLL equals `results.csv` for every evaluation set; estimates are finite; the selected bandwidth and whether it sits on a
grid edge are recorded. Diagnostic: for each bin, CE_KL(uncalibrated) − CE_KL(method) should equal NLL(uncalibrated) − NLL(method)
in the population (temperature scaling keeps H(Y|g)); the gap between the two measures estimator error.

## 6. Interpretation limits
Same cited method, but the ReCalX authors' implementation choices are unknown (estimator form, bandwidth rule, aggregation).
Our data preparation, models and TS sample differ. Agreement or disagreement with Table 1 is not proof either way. The test set is reused.

## 7. Synthetic validation results (recorded before any real-data estimate; `results/cekl/synthetic_summary.csv`)
- Unit test against a naive transcription of the equations: max abs difference 1.5e-13.
- **8 of 10 cases pass. Two fail at n = 5,014:** S1 (truth 0.0366, mean abs error 0.0115) and S4 ties (truth 0.0360, error 0.0057);
  tolerance 0.005. All cases pass at n = 11,542; the calibrated and constant cases pass at both sizes.
- Cause: the leave-one-out likelihood rule selects the smallest grid bandwidth (1e-4) in the miscalibrated cases. It optimises the
  density of the predictions, not the estimate of E[Y|g], and under-smoothing biases the estimate **upward** (S1 n = 5,014: 0.048 vs
  0.037). Fixed h = 1e-3 was closer in these cases (0.040); h = 1e-2 and 2e-2 biased downward (0.032, 0.030).
- **Decision: no setting is changed.** The primary rule stays the one the methods paper states (LOO likelihood, without visual
  inspection); the declared fixed-h values are reported beside it. Consequence: primary values at Credit's n = 5,014 may be high by
  up to about 0.01.
