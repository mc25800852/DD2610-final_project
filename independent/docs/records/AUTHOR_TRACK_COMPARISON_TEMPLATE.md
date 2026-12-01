# Template: independent track vs author-code track (fill in only after both tracks are frozen)

Status: **blank template**. Created 2026-11-22 without access to any author-track code, results or notes. The independent
column of the component table is pre-filled from `SPEC_v0.md` / `SPEC_RR_v0.md` (frozen archive `frozen_archive_independent_v1.zip`).

**Frozen version to compare against (2026-12-01): `frozen_archive_independent_v3.zip`** (v2 plus the ImageNet robustness
experiment, stage 3a). Its component table additionally relies on `SPEC_RR_r2.md`, `SPEC_CEKL_r0.md` and `SPEC_IMG_r0.md`.
v1 and v2 are unchanged.

## Rules
1. The independent track is frozen first (archive above). Author-track details must not be used to change the frozen version.
   Corrected versions get a new name (v2, ...) and a diff against v1; v1 stays unchanged.
2. The comparison is filled by a person who holds both tracks. If this track's author (the assistant) is shown author-track code
   or results, that exposure is reported before anything else is done (project brief).
3. A difference is classified as one of: **identical**, **equivalent** (different code, same function, shown by a test),
   **different choice** (both consistent with the paper), **unknown**, **suspected defect** (in either track, with evidence).
   "Different choice" and "defect" are not the same; do not label a difference a bug without a reproducing example.
4. Numeric agreement is judged only on identical inputs (same data version, split, base model and mask), otherwise it is a
   difference in design, not in code.
5. Comparisons that need the paper's CE_KL estimator are marked **unavailable** for this track. Same-metric comparisons
   (NLL, Brier, ECE15) remain meaningful if both tracks compute them.
6. Report disagreements and negative results in full, including the independent track's remove-and-retrain pilot result
   (opposite to the paper's direction at 3/7).

## A. Component-level comparison
`AUTHOR_TRACK_component_comparison.csv` (27 rows, C20-C27 for the image experiment, columns: paper statement, our implementation and label, blank author column,
relation, plausible effect, evidence). Label key: P paper-explicit; A assumption; C project decision; D deviation.

## B. End-to-end comparison (fill the blanks)
Use the same dataset/version, split seed and training seed in both tracks when comparing numbers. If the tracks differ in any of
these, state which and compare only trends.

| Dataset | Budget | M | Metric (mean over runs) | Condition | Independent track | Author track | Paper | Comparable? |
|---|---|---|---|---|---|---|---|---|
| Electricity | 200 | 5 | NLL avg over bins | uncalibrated / TS clean / TS pooled / ReCalX | see `results/kaggle_grid_primary_std/analysis/summary.csv` | | n/a (CE_KL only) | same-metric only |
| Electricity | 200 | 5 | ECE15 max over bins | same | same file | | n/a | same-metric only |
| Electricity and Credit | 200 | 5 | CE_KL avg and max over bins | same | `CEKL_RESULTS.md` (post-hoc, added 2026-11-29) | | Table 1 | only with the estimator settings stated |
| Credit | 200 | 5 | the same three rows | same | same file | | | |
| both | any | any | clean-test NLL | same | same file | | | same-metric only |
| both | any | any | fitted temperatures per bin | ReCalX | `temps.csv` | | | compare shape: increasing with severity |
| Electricity and Credit | 200 | 5 | remove-and-retrain, top-k loss increase, k=1..5 | uncalibrated vs ReCalX | `RR2_RESULTS.md` | | Fig. 4; top-3: +33% vs +24% | direction and size |
| ImageNet (DenseNet121, zero baseline) | - | 5 | S_AVG and S_MAX per explainer | uncalibrated vs ReCalX | `IMG_RESULTS.md` | | Table 3 | direction; size only with the same formula and explainer settings |

## C. Questions to answer once filled
- Which paper claims hold in both tracks, in only one, in neither?
- For each difference in the component table, is the plausible effect large enough to explain a difference in section B?
  Test it by changing **one** component at a time in a copy of the independent code (new version), not by editing v1.
- Which independent-track assumptions did the author track confirm, contradict, or leave unknown? Record the answer without
  rewriting the original assumption entries.
- What remained unexplainable, and what would be needed (data, seeds, code details) to explain it?

## D. Sign-off
| Item | Filled by | Date | Notes |
|---|---|---|---|
| Independent archive hash checked | | | v3 zip sha256 in ERROR_LOG #48 (v2: #40, v1: #28) |
| Author track frozen | | | |
| Component table | | | |
| End-to-end table | | | |
