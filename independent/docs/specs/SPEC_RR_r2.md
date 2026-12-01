# Remove-and-retrain protocol r2 (paper-only track), APPROVED and FROZEN 2026-11-29

Status: **frozen 2026-11-29, before any r2 ranking, retraining or test result.** The user approved starting with the proposed
options (section 14). The r1 pilot (`SPEC_RR_v0.md`, `RR_RESULTS_SUMMARY.md`, `results/kaggle_rr_pilot_electricity/`) is preserved
unchanged in `frozen_archive_independent_v1.zip`. Labels: **[P]** paper-explicit, **[Q]** project choice, **[A]** assumption,
**[D]** deviation, **[I]** protocol interpretation. By the freeze date a post-hoc CE_KL analysis of the calibration grid had also been
run (`CEKL_RESULTS.md`); it does not enter this protocol.

## 0. r2 was designed AFTER observing the r1 pilot
What r1 showed (Electricity, one base model): at 1/7 both predictors removed nswprice (no comparison possible); at 3/7 the
ReCalX ranking raised test CE by +0.1034 vs +0.1098 for the uncalibrated ranking, ReCalX − uncalibrated = −0.0065 in 3/3 retraining
seeds (opposite to the paper's direction), resting on a near-tied rank 3 (period vs nswdemand). The test partition has been
inspected many times (`TEST_SET_HISTORY.md`).

Therefore r2's extensions are **fidelity and coverage extensions**, not tuning:
- sequential top-1…5 removal, the paper's own B.4 design;
- three base models and a second dataset, because r1 had one base model;
- diagnostics (bootstrap, estimator check) that were not in r1.

What would be tuning, and is excluded: choosing the ranking rule, the target, the aggregation, the removal counts, or the
metric by which one looks best on test CE. A1 and A2 stay as in r1; alternatives only appear as separately labelled
sensitivity analyses (§9). Because the design follows an observed result, r2 results are **not** an independent confirmation of
anything seen in r1, and a rerun on this test partition is never described as an untouched evaluation.

## 1. Questions
1. Do ReCalX rankings select features whose sequential removal hurts a retrained MLP more than uncalibrated rankings do?
   (Electricity and Credit, three base models each.)
2. How large is that difference compared with random removal and with the variability that we can measure?
3. How stable are the rankings themselves?

## 2. Paper-explicit vs ours
| Item | Status |
|---|---|
| Shapley global ranking from 1000 **training** samples, mean replacement, uncalibrated vs ReCalX [B.4] | P |
| Remove top 5 features one at a time; retrain from scratch after each removal; seeds 0/123/456; ≤30 epochs; patience 5; test CE averaged over seeds [B.4] | P |
| Whether the ranking is recomputed after each removal | **not stated** → [I] fixed ranking (§4) |
| Explained output, local→global aggregation, estimator, tie rule | A1, A2, A3, A6 as r1 |
| Early-stopping split, batch size, learning rate | A (as r1) |
| 20%/40% removal levels | Q (project proposal): reuse the same jobs where counts coincide (§5) |
| Electricity and Credit only; MLP only; Shapley only | scope [Q] |

## 3. Frozen inputs
- **Base models:** the six Kaggle primary-grid models (Electricity and Credit × base seeds 0, 1, 2, standardised), each with its
  ReCalX temperatures at **budget 200, draw 0, M 5** from `temps.csv`. Model sha256 and parameter hashes are recorded; the ReCalX
  refit by the grid recipe is checked (bins 0…B−2, relative error < 1e-4).
- **Base seed ≠ retraining seed.** Base seeds 0, 1, 2 are three trained base classifiers (they change the rankings). Retraining
  seeds 0, 123, 456 are the retraining randomness (paper). Reusing the value 0 does not link the two roles.
- **Explanation samples:** 1000 training samples per dataset, the same ids for all base models and both predictors (rng
  [4000, OpenML id], as r1, so base seed 0 reproduces the r1 ranking).
- **Shapley:** permutation sampling, **P = 64** for Electricity (as r1). For Credit (d = 10) P is chosen **before retraining** by a
  pre-declared rule using training samples only: the smallest P ∈ {64, 128, 256} for which, on the 200 preselected samples, the
  sampled global ranking matches the exact-Shapley ranking with Kendall τ ≥ 0.9 and an identical top-5 set for all 3 base models × 2 predictors.
  No test output is used. Same permutations for both predictors (common random numbers).
- **Target class (A1):** fixed per original sample = the uncalibrated model's predicted class; unchanged across coalitions, predictors and estimators.
- **Aggregation (A2):** mean |φ| over samples; signed mean as a diagnostic; ties → lower feature index.

## 4. Ranking [I]
For each (dataset, base seed, predictor) a **single global ranking is computed once, before any feature is removed**. For
k = 1…5 the removed set is the first k features of that same ranking (nested). The evaluation classifier is retrained from
scratch for each removed set; **the ranking is not recomputed after removal.** B.4's "sequentially removed one by one" is
ambiguous about re-ranking; this is a protocol interpretation, not a paper fact.

## 5. Removal sets and the project's 20%/40% levels
- No removal; ranked nested top-k, k = 1…5, for 3 base seeds × 2 predictors; matched-size random sets, **5 per k**, keyed by
  (seed 3000, OpenML id, k) exactly as r1 (shared across base seeds and predictors); the random reference per retraining seed is the mean over its 5 sets.
- Project levels (round half up, exact arithmetic): Electricity d = 7: 20% → k = 1, 40% → k = 3 (reported 1/7 and 3/7; not exact percentages).
  Credit d = 10: 20% → k = 2 and 40% → k = 4 (exactly 2/10 and 4/10). All four counts lie in 1…5, so the project levels
  **are** the top-k jobs for those k; nothing is trained twice.

## 6. Retraining jobs and cache
- **Job key** = (dataset, split recipe and seed, standardisation, retained feature set, training configuration [3×64, dropout 0.2, Adam 1e-3, batch 256, ≤30 epochs, patience 5], retraining seed).
  The key does not contain the base seed or the predictor, because the retrained model depends only on the retained columns: identical jobs from different rankings, base models, predictors or levels are trained once.
- A job is trained on train, early-stopped on model_sel, and evaluated once on test **only in the last stage**.
- r1 jobs: the 13 Electricity feature sets of r1 (39 jobs) have the same key. Default (decision U1): import their r1 test CE as cache hits with
  `source = r1` and re-verify 3 jobs (no-removal, seeds 0/123/456; about 21 s) as a cross-run determinism check; mismatches stop the run.

## 7. Outcomes (declared now)
- Per job: test CE and accuracy. Per (dataset, base seed, k): ΔCE(predictor) = CE(top-k) − CE(no removal) per retraining seed; relative % as in the paper.
- **Primary contrast:** D(k) = CE(top-k, ReCalX) − CE(top-k, uncalibrated), per retraining seed, then the mean over retraining seeds, **for every k = 1…5 and every base seed**, reported separately. No k is singled out afterwards (the paper's "top 3" for Electricity is shown but not primary).
- Identical sets give D = 0 exactly; the number of identical (base seed, k) cells is reported.
- Across the three base seeds: the three values, their mean and range; no p-values.
- References: ΔCE of random removal (mean over its 5 sets, with the min/max set) and of no removal.
- Retraining-seed SD is reported as retraining noise only; the dominant source of variability is **an empirical question**, to be assessed with the decomposition in §8, not assumed.

## 8. Diagnostics (no retraining per diagnostic)
1. **Attribution-sample bootstrap:** 1000 resamples of the 1000 local-attribution vectors per (dataset, base seed, predictor): P(top-k set = primary top-k set) for k = 1…5; rank-position distribution; for each adjacent pair (rank k, k+1) the bootstrap distribution of the mean|φ| gap; and P(the two predictors' top-k sets differ). Informational estimate of how many extra sets (probability ≥ 5%) a full coverage would need (not run).
2. **Estimator check** (as r1): exact vs 64-permutation Shapley on 200 preselected training samples per (dataset, base seed): errors, ranking agreement, top-k agreement; and the adaptive-P rule for Credit (§3).
3. **Variance decomposition (descriptive):** variation of test CE over retraining seeds (given a set), over base seeds (via differing rankings), and the within-bootstrap ranking instability; calibration-draw variation is **not** measured here (one draw fixed). Which is largest is reported, not presupposed.
4. Checks (blocking): model hashes, ReCalX refit, explanation ids ⊂ train, A1 target unchanged, argmax unchanged under ReCalX, Shapley efficiency, nestedness (top-k ⊂ top-(k+1)), set sizes, no duplicate job keys, input dimension = retained count, retraining repeatability, r1 determinism spot-check.

## 9. Sensitivity analyses (separate; not run with the main experiment)
Run only after the main r2 results exist and you approve. Each re-ranks with one change and retrains only sets not already cached.
| ID | Change from the main r2 | Exact definition |
|---|---|---|
| SA1 | target class (A1) | v(S) = probability the model assigns to the **true label** of the training sample (train labels only), same coalitions |
| SA2a | aggregation (A2) | per-sample normalised attributions |φ_j(x)|/Σ_i|φ_i(x)|, then the mean over samples |
| SA2b | aggregation (A2) | root-mean-square √(mean φ_j²) |
Reported as sensitivity only. No sensitivity setting replaces the main one, and none is chosen by test CE. Upper bound of new jobs: 3 analyses × 2 datasets × ≤ 30 ranked sets × 3 seeds = 540; typical cost far lower because of caching.

## 10. Job counts and runtime
Measured retraining time (Kaggle CPU): Electricity 6.88 s mean per job (n = 39, SD 0.39, range 5.6–7.3), from r1. Credit: 3.4–3.65 s for the
30-epoch grid training of the 10-feature base model (3 trainings). Credit **retraining** time has not been measured, so the Credit
numbers below are an extrapolation; the first six Credit jobs will print their time before the remaining jobs run (stop-and-check gate).

| Quantity | Electricity (d = 7) | Credit (d = 10) |
|---|---|---|
| distinct feature sets, upper bound | 1 (none) + 25 (random: 5 × k) + 30 (ranked: 3 bases × 2 predictors × 5) = 56 | 56 |
| jobs (× 3 retraining seeds), upper bound | 168 | 168 |
| of which already in r1 (cache hits) | 39 (13 sets) | 0 |
| new jobs, upper bound | ≤ 129 (about 15 min at 6.9 s) | ≤ 168 (about 10 min at 3.5 s, extrapolated) |
| lower bound on sets (all six rankings share prefixes) | about 31 (none + 25 random + 5 ranked), minus r1 overlap | about 31 |
Main r2 total: **at most 297 new retraining jobs, about 25 minutes of CPU (no GPU)**, plus explanations (seconds) and the bootstrap (seconds).
The exact deduplicated count is printed by a plan stage (rankings only, training samples only, no test access) before any retraining starts.
Sensitivity (§9): ≤ 540 additional jobs ≈ 47 min worst case.

## 11. Metrics note (for the calibration part of the project)
NLL, Brier and ECE15 are reported together, because they measure different things:
- **NLL** (proper score): penalises confident errors heavily; contains both calibration and information (refinement) parts; the held-out NLL of a calibrated model is *not guaranteed* to improve. A per-bin temperature fit minimises the cross-entropy on the finite calibration sample, which may or may not generalise to the held-out set.
- **Brier** (proper score, range [0, 2] here): bounded, less sensitive to extreme errors than NLL.
- **ECE15** (top-label, 15 equal-width bins): binned confidence-vs-accuracy gap; it ignores non-top classes, depends on the binning, and can be near zero for an uninformative predictor (e.g. constant 0.5 predictions on balanced classes). It is **not** equivalent to CE_KL and is not treated as more trustworthy than the proper scores.
- **CE_KL** (the paper's estimator, ref. [20]) is not reproduced; only comparisons that need it are "unavailable". Same-metric comparisons remain valid.

## 12. Unresolved decisions (need your answer before freezing r2)
- **U1** r1 jobs: import their results as cache hits plus a 3-job determinism check (proposed), or rerun them (about 4.5 min)?
- **U2** Credit Shapley budget: use the pre-declared adaptive P rule (§3), or fix P = 64 for both datasets?
- **U3** Random reference: 5 sets per k (as r1) acceptable? (Electricity k = 1 has only 7 possible sets.)
- **U4** Explanation samples: the same 1000 training ids for all base models (proposed; isolates the base-model effect, with sample variability handled by the bootstrap), or a different draw per base seed?
- **U5** Reporting across base seeds: per seed plus mean and range (proposed); no pooled significance test.
- **U6** Credit baseline: the training mean of raw Credit features is inflated by outliers (e.g. RevolvingUtilization max 22,000); the paper says "feature mean in the training dataset", so we keep it and flag the consequence, or you may prefer a robust baseline as a separate variant.
- **U7** Whether the sensitivity analyses SA1/SA2a/SA2b are wanted at all, and which.

## 13. Outputs
`rr2_out/`: `plan.csv` (deduplicated job list, with sources), `estimator_check.csv`, `global_importance.csv`, `bootstrap_rankings.csv`,
`selected_sets.csv`, `retrain_results.csv`, `paired_differences.csv`, `checks.csv`, `timings.csv` (explanation, bootstrap, retraining, test
evaluation separately), `run_meta.json` with code sha256 computed on LF-normalised text. r1 and r2 outputs are never mixed in one file without a `source` column.

## 14. Approved decisions and clarifications (2026-11-29, before implementation was run on real data)
| ID | Decision |
|---|---|
| U1 | Import the r1 jobs as cache hits; first retrain no-removal (seeds 0/123/456) and require identical epochs and model-selection CE, and identical test CE in the final stage (tolerance 1e-6). A mismatch stops the run. The documented fallback is `import_r1=False` (rerun those jobs), recorded in the error log |
| U2 | Adaptive P rule for Credit (section 3). **Added clarification:** the sampled values compared are the 200 preselected rows of the 1000-sample run at that P; if no P in {64, 128, 256} passes, P = 256 is used and the failure is reported |
| U3 | 5 random sets per k |
| U4 | The same 1000 explanation ids for all base models |
| U5 | Per base seed, plus mean and range; no p-values |
| U6 | Training-mean baseline kept for Credit |
| U7 | Sensitivity analyses SA1/SA2a/SA2b are **not** run; they need a separate approval |
Further implementation clarifications: the bootstrap resamples the same sample indices for both predictors of a base model (seed
[7000, OpenML id, base seed]); the Credit time gate raises an error if the projection after six Credit jobs exceeds 60 minutes.
Implementation record (2026-11-29, still before any real-data ranking or retraining):
- Code: `remove_retrain2.py` (LF-normalised sha256 990574ef5f608786…), notebook `rr2.ipynb` (31294c40f26eeb71…), six frozen bases in `rr2_frozen/`.
- Shapley-efficiency tolerance is 1e-6 (not r1's 1e-8): float32 batch-position noise, ERROR_LOG #37.
- Output names differ from section 13: `bootstrap_topk.csv`, `bootstrap_rank_positions.csv`, `bootstrap_uncovered_sets.csv`, `p_rule.csv`,
  `checks_plan.csv`, `checks.csv`, `condition_results.csv`, `delta_vs_none.csv`, `primary_contrast.csv`, `across_bases.csv`,
  `variance_description.csv`. The shared random and no-removal references are attached to every base seed in `condition_results.csv`.
- Verified locally without test access: six base parameter hashes, baselines (difference 0), ReCalX refits (max relative error 1.5e-9).
- Synthetic smoke test: 59/59 checks (fresh) and 65/65 (with r1-style import; results identical to the fresh run).

