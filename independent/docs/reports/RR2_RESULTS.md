# Remove-and-retrain r2: factual results (Kaggle, 2026-11-29)

Protocol: `SPEC_RR_r2.md`, frozen before the run. Raw outputs: `results/rr2/` (zip md5 2124cafc53c77e2c7ed800859562a9af).
Printing script: `python analyze_rr2.py results/rr2`.

**Read first**
- r2 was designed after observing the r1 pilot; the test split has been used repeatedly. Not an untouched evaluation.
- Six frozen base models (2 datasets × base seeds 0,1,2), ReCalX at budget 200, draw 0, M 5; one fixed ranking per model and predictor.
- 3 retraining seeds; one calibration draw; no p-values.
- A retrained model depends only on the removed set and retraining seed. When base models choose the same sets, their contrasts are
  **the same models counted again**, not independent replications.
- Differences from the paper: dataset variants, standardisation, own Shapley estimator, assumed target / aggregation / fixed ranking.

## Integrity
- 89/89 checks passed. Code hashes match the frozen files; six base-model hashes match.
- Environment identical to r1. The r1 determinism check reproduced no-removal epochs, validation and test CE (differences ≤ 6e-17); 39 r1 jobs imported unchanged, 144 trained.
- Shapley budget: P = 64 for both datasets (Credit passed the pre-declared rule: minimum τ 0.956, top-5 sets equal).
- Runtime: 657 s total, of which retraining 599 s (mean per job: Electricity 6.7 s, Credit 2.7 s); explanations about 3 s.

## Rankings (mean |φ|)
- **Credit:** both predictors give the same top 5 in the same order for all three base models: 90DaysLate, 30-59 PastDue, 60-89 PastDue, MonthlyIncome, age.
- **Electricity:** nswprice first everywhere. ReCalX: nswprice, nswdemand, date, period, transfer in all three base models. Uncalibrated: date is second; ranks 3–4 swap between period and nswdemand.

## Primary contrast D(k) = test CE(top-k ReCalX) − test CE(top-k uncalibrated)
Positive = removing ReCalX's features hurts more (the paper's direction).
- **26 of 30 cells (dataset × base × k) have identical removed sets (D = 0).** All 15 Credit cells are identical.
- Electricity, k = 2: D = **+0.0057** (SD over retraining seeds 0.0011; 3/3 seeds) for all three base models. It is one contrast:
  {date, nswprice} vs {nswprice, nswdemand}.
- Electricity, k = 3, base 0 only: D = **−0.0065** (0/3 seeds positive): {date, period, nswprice} vs {date, nswprice, nswdemand} (the r1 result).
  Base models 1 and 2 choose identical sets at k = 3.
- Project levels: Electricity 1/7 D = 0; 3/7 D = −0.0065, 0, 0. Credit 2/10 and 4/10 D = 0.

## Mean test CE (over base models and retraining seeds)
| Removed | Elec uncal | Elec ReCalX | Elec random | Elec paper* | Credit uncal = ReCalX | Credit random | Credit paper* |
|---|---|---|---|---|---|---|---|
| 0 | 0.462 | 0.462 | 0.462 | 0.44 | 0.511 | 0.511 | 0.52 |
| 1 | 0.542 | 0.542 | 0.486 | 0.53 | 0.539 | 0.522 | 0.54 |
| 2 | 0.551 | 0.557 | 0.490 | 0.55 | 0.595 | 0.523 | 0.57 |
| 3 | 0.567 | 0.565 | 0.540 | 0.56 / 0.60 | 0.644 | 0.558 | 0.65 |
| 4 | 0.615 | 0.615 | 0.586 | 0.61 | 0.651 | 0.569 | 0.65 / 0.66 |
| 5 | 0.622 | 0.622 | 0.583 | 0.61 | 0.670 | 0.578 | 0.67 |

\*Approximate values read from the paper's Figure 4 (MLP); where two are given: uncalibrated / ReCalX for Electricity k=3 and Credit k=4.

## Random reference
- Ranked removal raises CE more than the random mean at every k in both datasets.
- Credit: ranked sets exceed every sampled random set for k = 2–5 (k = 1: one random set is the top feature).
- Electricity: some random sets exceed the ranked sets at k = 3, 4 and 5 (e.g. k = 4: +0.204 vs +0.153), so the mean-|φ| ranking does not
  select the most damaging subset there.

## Ranking stability and variability
- Attribution-sample bootstrap: Credit top-k sets are stable (≥ 0.978) except base 1 uncalibrated k = 2 (0.78). Electricity near-ties:
  base 0 ReCalX k = 3 stable in 0.72 (rank 3–4 gap 0.0013, interval includes 0) — the negative contrast rests on it; base 0 uncalibrated
  k = 2 0.82; base 2 uncalibrated k = 2 0.72.
- Probability that the two predictors' sets differ at k = 2: 0.985, 0.999, 0.724 (base 0, 1, 2).
- Sets with ≥ 5% bootstrap frequency that were not retrained: 3 (`bootstrap_uncovered_sets.csv`).
- Retraining-seed SD of test CE given a set: 0.0005–0.0018. Base models changed the removed sets only for Electricity uncalibrated k = 3.
  Calibration-draw variation was not measured.
- Estimator check: sampled vs exact on the same 200 samples τ ≥ 0.956; mean absolute error 0.004–0.007. The 1000-sample ranking differs
  from the 200-sample exact ranking in a few top-k sets (near-ties).

## Conclusion within scope
- The paper's statement that ReCalX rankings give consistently steeper loss increases is **not reproduced**: rankings mostly coincide;
  of the two distinct Electricity contrasts one goes in each direction, and Credit shows no difference.
- The overall loss-versus-removal curves are close to the paper's Figure 4.
- The paper's own MLP curves for these datasets differ at only one k each (Electricity 3, Credit 4); ours differ at other places.
- This does not refute the claim in general: two datasets, MLP only, our estimator and assumptions.
