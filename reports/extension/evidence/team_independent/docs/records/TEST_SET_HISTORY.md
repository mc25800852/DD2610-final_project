# Test-set inspection history (paper-only track)

The 30% test partition (data_split_seed 0; Electricity 11,542 cases, Credit 5,014 unique cases after the same split recipe) has been
used repeatedly. **No result below is an untouched evaluation.** This file is append-only; later entries must not rewrite earlier ones.

| # | Date | Run | What touched the test partition | What was done with the outputs |
|---|---|---|---|---|
| 1 | 2026-11-21 | `exploratory/synthetic_smoke_out` | SYNTHETIC data only | smoke test; no real test data |
| 2 | 2026-11-21 | `exploratory/local_debug_pilot_electricity_raw` (local CPU, raw features) | Electricity test, perturbed and clean | debugging; observed the exploding last-bin T (ERROR_LOG #3, #7) |
| 3 | 2026-11-21 | `exploratory/local_debug_grid_raw` (68 s) | Electricity and Credit test | debugging; observed that raw Credit does not learn (ERROR_LOG #12). This run wrote test outputs before the standardisation decision, so they were available when that decision was made, although the diagnosis itself used training and model-selection loss (ERROR_LOG #12–13) |
| 4 | 2026-11-21 | `quick_debug`, `quick_std` (deleted before the preservation instruction) | test outputs seen | ERROR_LOG #15 |
| 5 | 2026-11-21 | `exploratory/mtq_std` (local, standardised, one configuration) | Electricity test | mechanical test of the r3 code |
| 6 | 2026-11-21 | Kaggle pilot (`results/pilot_kaggle_electricity_seed0`) | Electricity test | pilot timing and checks |
| 7 | 2026-11-21 | Kaggle primary grid (`results/kaggle_grid_primary_std`) and raw diagnostic grid | both datasets, all conditions | the primary calibration results; design frozen before this run, no tuning on its outcomes |
| 8 | 2026-11-21 | Kaggle remove-and-retrain pilot r1 (`results/kaggle_rr_pilot_electricity`) | Electricity test, retrained classifiers (45 model evaluations) | protocol r1 frozen before the run; the 3/7 result was opposite to the paper |
| 9 | 2026-11-22 | r2 design (this document set) | **designed after observing #8** | see SPEC_RR_r2.md §0 |
| 10 | 2026-11-29 | Post-hoc CE_KL estimation (SPEC_CEKL_r0.md) | the primary grid's saved test logits (both datasets, budget 200, M 5) | estimator settings fixed before computing; designed after seeing NLL results and the paper's values |
| 11 | 2026-11-29 | Kaggle remove-and-retrain r2 (`results/rr2`) | both datasets, 144 new retrained classifiers evaluated; 39 r1 results imported (3 re-evaluated for determinism) | protocol frozen before the run; no change afterwards |
| 12 | 2026-11-29/30 | Kaggle ImageNet robustness 3a (`results/img3a`) | 200 ImageNet validation images, first use; images 101-200 were computed twice (files of the first computation lost, its screen output seen by the user) | protocol r2 frozen before the run; no change between executions; undefined-LIME handling added post-hoc (ERROR_LOG #45) |

Rule for all later work: protocol decisions are fixed before the corresponding test outputs are produced, and a rerun on this
test partition is never described as a new untouched evaluation.
