# CE_KL on the primary calibration grid: post-hoc results (2026-11-29)

Protocol: `SPEC_CEKL_r0.md` (settings fixed before any real-data estimate; no setting changed afterwards). Estimator from the paper's
reference [51]/[20] (arXiv preprint). Raw outputs: `results/cekl/`. Code: `cekl.py`, `cekl_summary.py`.

**Read first**
- Post-hoc: designed after seeing NLL results and Table 1. The test set is reused.
- The same cited method, but the ReCalX authors' estimator choices are unknown. Data version, standardisation, models and the TS
  sample (200 here, 1,000 in the paper) differ. Closeness is not exact reproduction.
- Configuration: budget 200, M = 5; 9 runs (3 training seeds × 3 calibration draws). AVG / MAX over non-empty bins (Electricity 8, Credit 10).
- NLL recomputed from the saved logits matches the grid results in all 648 rows.

## Primary estimator (direct, leave-one-out bandwidth), mean over 9 runs (SD)
| Dataset | Method | CE_KL avg | paper | CE_KL max | paper |
|---|---|---|---|---|---|
| Electricity | uncalibrated | 0.047 (0.009) | 0.042 | 0.109 (0.034) | 0.153 |
| | TS clean | 0.070 (0.028) | 0.045 | 0.148 (0.068) | 0.166 |
| | TS pooled (ours) | 0.024 (0.005) | – | 0.045 (0.009) | – |
| | ReCalX | 0.011 (0.002) | 0.010 | 0.019 (0.005) | 0.016 |
| Credit | uncalibrated | 0.192 (0.004) | 0.213 | 0.527 (0.012) | 0.476 |
| | TS clean | 0.146 (0.022) | 0.264 | 0.398 (0.061) | 0.596 |
| | TS pooled (ours) | 0.058 (0.002) | – | 0.090 (0.005) | – |
| | ReCalX | 0.025 (0.002) | 0.036 | 0.050 (0.002) | 0.053 |

Reduction of the maximum, ReCalX vs uncalibrated (ratio of the 9-run means): Electricity 83% (paper 89.4%), Credit 91% (paper 88.8%).

## Per bin, primary estimator (mean over 9 runs; bin 0 = clean)
| Bin | Elec uncal | Elec TS | Elec ReCalX | Credit uncal | Credit TS | Credit ReCalX |
|---|---|---|---|---|---|---|
| 0 | 0.006 | 0.012 | 0.012 | 0.003 | 0.007 | 0.007 |
| 1 | 0.009 | 0.019 | 0.008 | 0.008 | 0.009 | 0.010 |
| 2 | 0.018 | 0.035 | 0.009 | 0.029 | 0.024 | 0.024 |
| 3 | – | – | – | 0.061 | 0.046 | 0.036 |
| 4 | 0.034 | 0.056 | 0.012 | 0.112 | 0.084 | 0.043 |
| 5 | 0.053 | 0.079 | 0.016 | 0.177 | 0.134 | 0.050 |
| 6 | – | – | – | 0.252 | 0.191 | 0.044 |
| 7 | 0.067 | 0.096 | 0.019 | 0.328 | 0.248 | 0.026 |
| 8 | 0.094 | 0.127 | 0.014 | 0.421 | 0.320 | 0.007 |
| 9 | 0.098 | 0.135 | 0.000 | 0.527 | 0.398 | 0.000 |

## Findings
1. **Miscalibration grows with perturbation severity** (uncalibrated: monotone over the non-empty bins in both datasets, run means).
2. **ReCalX has lower AVG and MAX than every other condition in 9/9 runs**, for both datasets and for all five estimator settings.
3. **Clean TS:** Electricity: worse than uncalibrated (agrees with the paper's direction; larger gap here). Credit: better than
   uncalibrated on AVG and MAX (**opposite** to the paper).
4. **Clean inputs (negative result):** in bin 0, ReCalX/TS clean have higher CE_KL than uncalibrated (0.012 vs 0.006; 0.007 vs 0.003).
5. **Bandwidth sensitivity:** uncalibrated and TS values move little; **ReCalX values depend strongly on the bandwidth**:

| ReCalX avg / max | LOO (primary) | h = 1e-3 | h = 1e-2 | h = 2e-2 | via risk |
|---|---|---|---|---|---|
| Electricity | 0.011 / 0.019 | 0.009 / 0.015 | 0.007 / 0.011 | 0.006 / 0.011 | 0.011 / 0.019 |
| Credit | 0.025 / 0.050 | 0.020 / 0.043 | 0.011 / 0.025 | 0.009 / 0.020 | 0.024 / 0.048 |

   So how close ReCalX comes to the paper depends on a setting the ReCalX paper does not state. The ordering does not.
6. **Estimator diagnostics:** the leave-one-out rule chose a grid-edge bandwidth in 68% (Electricity) and 33% (Credit) of evaluation
   sets (always the lower edge, 1e-4). The synthetic tests showed upward bias of up to about 0.01 at n = 5,014 in that situation.
   The identity check (difference in CE_KL = difference in NLL) has mean absolute gap 0.0012 (Electricity) and 0.0040 (Credit), max 0.016.
