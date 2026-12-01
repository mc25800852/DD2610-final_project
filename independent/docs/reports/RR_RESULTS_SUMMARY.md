# Remove-and-retrain pilot (Electricity): factual summary (Kaggle, 2026-11-21)

Protocol: `SPEC_RR_v0.md` r1, frozen before this run. Raw outputs: `results/kaggle_rr_pilot_electricity/`
(zip md5 fa81b5f7163e8cf843713bd3dc0c8ad6). Kaggle CPU, Python 3.13.18, torch 2.11.0+cpu, numpy 2.1.3.

**Read first**
- One frozen base model (base seed 0) and one ReCalX configuration (budget 200, draw 0, M 5).
- The 3 retraining seeds capture retraining noise only. Base-model, explanation-sample and calibration-draw variation are **not** captured.
- n = 3, no p-values.
- The test split was reused from the calibration grid, so it is not untouched. No protocol parameter was changed after the results were seen.

## Integrity
- 18/18 checks passed. All are blocking except 3 DIAG rows.
- Frozen param hash ✓; ReCalX refit max rel 1.5e-16.
- The no-removal seed-0 retrain reproduces the base model exactly; its test CE of 0.4627 matches the grid's clean uncalibrated NLL.
- A1 target: fixed, unchanged after all runs, and equal to the clean ReCalX argmax. 28.8% of sampled coalitions have a perturbed argmax different from the fixed target, which confirms the target was not recomputed.
- Code hashes: four r3 modules identical to the frozen ones. `remove_retrain.py` on Kaggle is 0d67f56c…, equal to the local file after CRLF→LF normalisation (ERROR_LOG #26).

## Estimator check (written before retraining; diagnostic only)
| | uncalibrated | ReCalX |
|---|---|---|
| mean / max abs error vs exact (200 preselected train samples) | 0.0062 / 0.058 | 0.0053 / 0.046 |
| relative mean abs error | 7.6% | 9.6% |
| global ranking, sampled vs exact on the same 200 (Kendall τ, top-1, top-3) | 1.0, ✓, ✓ | 1.0, ✓, ✓ |
| primary (1000 samples) vs MC repeat (τ, top-3) | 1.0, ✓ | 1.0, ✓ |
| primary (1000 samples) vs exact on the 200 subset (τ, top-3) | 0.81, ✗ | 0.90, ✗ |

At the global level, Monte Carlo error from 64 permutations did not change any ranking. The top-3 disagreement is between **sample sets** (1000 vs 200), not between estimators: ranks 2–4 are close.
- Uncalibrated mean |φ|: date 0.093, period 0.089, nswdemand 0.084.
- ReCalX: date 0.046 vs period 0.045 at rank 3/4.

## Selected features (primary ranking, mean |φ|, documented assumption A2)
- Rank 1 for both: nswprice (mean |φ| 0.224 uncalibrated, 0.149 ReCalX).
- Uncalibrated order: nswprice, date, period, nswdemand, transfer, vicdemand, vicprice.
- ReCalX order: nswprice, nswdemand, date, period, transfer, vicdemand, vicprice.

| removed | uncalibrated | ReCalX |
|---|---|---|
| 1/7 | nswprice | nswprice (identical set) |
| 3/7 | date, period, nswprice | date, nswprice, nswdemand |

## Test-loss change vs no removal (paired by retraining seed; no-removal CE 0.4600–0.4627)
| removed | condition | mean ΔCE | SD over seeds | rel. % | seeds > 0 |
|---|---|---|---|---|---|
| 1/7 | top uncalibrated | +0.0806 | 0.0016 | +17.5 | 3/3 |
| 1/7 | top ReCalX | +0.0806 | 0.0016 | +17.5 | 3/3 (same set, so same models) |
| 1/7 | random (mean of 5 sets) | +0.0241 | 0.0011 | +5.2 | 3/3 |
| 3/7 | top uncalibrated | **+0.1098** | 0.0013 | +23.8 | 3/3 |
| 3/7 | top ReCalX | **+0.1034** | 0.0011 | +22.4 | 3/3 |
| 3/7 | random (mean of 5 sets) | +0.0786 | 0.0009 | +17.0 | 3/3 |
| 3/7 | **ReCalX − uncalibrated** | **−0.0065** | 0.0010 | −1.4 | 0/3 |

## Findings
1. **At 1/7, the explainers are indistinguishable.** Both rank nswprice first, so the comparison is trivially zero. Both beat the random-removal mean (+0.081 vs +0.024). One random set also drew nswprice.
2. **At 3/7, the ReCalX ranking produced a smaller loss increase than the uncalibrated ranking in 3/3 retraining seeds** (−0.0065 CE). This is the **opposite direction** to the paper's Electricity statement (top-3: ReCalX +33% vs uncalibrated +24%). Our values are +22.4% vs +23.8%.
3. **This 3/7 difference rests on a near-tie and is fragile.**
   - The two sets differ only in period (uncalibrated) vs nswdemand (ReCalX).
   - On the preselected 200-sample subset, both predictors' exact top-3 is the same set {nswprice, period, nswdemand}.
   - The seed SD (≈0.001) does not reflect this ranking uncertainty.
4. **Both explainer-selected 3/7 sets beat the random mean, but not every random set.** nswprice + vicprice + vicdemand gave +0.140, more than either explainer set.
5. **Runtime:** explanations took 0.41 s primary + 0.41 s diagnostics. Retraining took 268 s (39 unique trainings, about 6.9 s each). Total 289 s.
6. **Training:** 32 of 39 unique retrainings ran the full 30 epochs; 4 stopped at epoch 25 and 3 at epoch 29.

## Interpretation limits
- One base model and one dataset; no independent replication of the ranking step.
- Our set-based top-3 matches the paper's third sequential removal only if the paper keeps the original ranking fixed, which B.4 does not state.
- Differences from the paper:
  - dataset version (44120) and standardisation
  - our own Shapley estimator
  - mean |φ| aggregation and target choice (A1/A2)
  - training-epoch cap reached
- So this pilot does **not** reproduce the paper's remove-and-retrain advantage for ReCalX on Electricity. It also cannot refute it: it shows one fragile, near-tie case with a small effect in the opposite direction.
