# Frozen archive v3: paper-only independent ReCalX implementation (2026-12-01)

Immutable snapshot of the independent track **before any inspection of the author-code track**. It contains the files of v2 plus
the ImageNet robustness experiment. `frozen_archive_independent_v1.zip` and `..._v2.zip` are unchanged. Later versions need a
new name. Integrity: `MANIFEST.json` lists every file's sha256 (raw, and LF-normalised for text); the zip's own sha256 is in the
hand-off message and the live `ERROR_LOG.md` (#48, written after the freeze). Verify with
`python verify_archive.py frozen_archive_independent_v3.zip`.

## Sources and isolation
- ReCalX main paper and appendix; OpenML metadata and data files.
- With the user's authorisation (2026-11-29): one methods paper, the calibration-error estimator (ReCalX ref [51]/[20]), arXiv
  preprint; used only for the post-hoc CE_KL analysis.
- With the user's approval of stages 0-3a (2026-11-29): installed Captum, scikit-image, torchvision and Quantus defaults and
  source; ImageNet data and torchvision weights in the user-run Kaggle notebooks.
- The group proposal was read for scoping. The official code URL printed in it (and in the paper) was not opened.
- No author code, third-party ReCalX implementation or other member's work was accessed, as far as the audit shows
  (`ISOLATION_AUDIT.md`, with its limits).

## Contents
| Part | Files |
|---|---|
| Calibration grid (frozen 2026-11-21) | `recalx_core.py`, `checks.py`, `run_pilot.py`, `run_grid.py`, `analyze_grid.py`, `diagnose_training.py`, `grid.ipynb`, `pilot.ipynb`, `SPEC_v0.md`, `RESULTS_SUMMARY.md`, `results/kaggle_grid_*`, `results/pilot_*`, `results/kaggle_train_diagnostics` |
| Remove-and-retrain r1 and r2 | `remove_retrain*.py`, `rr_pilot.ipynb`, `rr2.ipynb`, `rr_frozen_electricity_seed0.npz`, `rr2_frozen/`, `SPEC_RR_v0.md`, `SPEC_RR_r2.md`, `RR_RESULTS_SUMMARY.md`, `RR2_RESULTS.md`, `analyze_rr2.py`, `results/kaggle_rr_pilot_electricity`, `results/rr2` |
| Post-hoc CE_KL | `cekl.py`, `cekl_summary.py`, `SPEC_CEKL_r0.md`, `CEKL_RESULTS.md`, `results/cekl` |
| ImageNet robustness (**new**) | `SPEC_IMG_r0.md`, `IMG_RESULTS.md`, `img_robust.py` (ran 3a), `img_robust_pilot.py` (ran the pilot), `img_pilot.ipynb`, `img_3a.ipynb`, `build_img*_notebook.py`, `analyze_img.py`, `results/imgp` (pilot), `results/imgp_r1` (pilot metrics recomputed), `results/img3a_b1` (images 1-100), `results/img3a` (all 200, with `analysis/`) |
| Tabular robustness (**proposal only, not run**) | `ROBUSTNESS_PROPOSAL_tabular.md` |
| Records | `ERROR_LOG.md` (to #47), `TEST_SET_HISTORY.md` (to #12), `PROMPTS.md`, `ISOLATION_AUDIT.md`, `results/KAGGLE_RUN_PROVENANCE.txt` |
| Comparison (blank author columns) | `AUTHOR_TRACK_COMPARISON_TEMPLATE.md`, `AUTHOR_TRACK_component_comparison.csv` |
| Not primary | `exploratory/`, `diagnostics/` |
| Builders | `build_notebook.py`, `build_rr_notebook.py`, `build_rr2_notebook.py`, `verify_archive.py`, `ARCHIVE_README.md` (v1), `ARCHIVE_README_v2.md` |

The notebook run cell used on Kaggle was edited by hand for batching and resuming (`img_3a.ipynb` holds the original cell); the
effective configuration of each batch is in its `run_info.json`.

## State of the findings
| Paper claim | Our result | Document |
|---|---|---|
| Miscalibration grows with perturbation severity (tabular) | supported (post-hoc CE_KL, monotone over non-empty bins) | CEKL_RESULTS.md |
| ReCalX reduces calibration error most (tabular) | supported: lowest average and maximum in 9/9 runs; absolute ReCalX values depend on the estimator bandwidth | CEKL_RESULTS.md, RESULTS_SUMMARY.md |
| Predicted classes unchanged | checked | RESULTS_SUMMARY.md |
| Clean temperature scaling often fails | mixed: Electricity agrees, Credit opposite; our TS used 200 cases (paper 1,000) | CEKL_RESULTS.md |
| ReCalX rankings give consistently larger loss increases | **not reproduced, not refuted** | RR2_RESULTS.md |
| ReCalX makes explanations more robust (Table 3; partial: DenseNet121, zero baseline) | Feature Ablation: same direction. KernelSHAP: same direction, much smaller; none for S_AVG with independent seeds. LIME: no valid comparison. Magnitudes not reproduced | IMG_RESULTS.md |

## Environment
- Tabular, Kaggle CPU: Python 3.13.18, torch 2.11.0+cpu, numpy 2.1.3, pandas 2.3.3.
- Image, Kaggle Tesla T4: Python 3.13.16, torch 2.11.0+cu130, numpy 2.1.3, torchvision 0.26.0, captum 0.9.0, scikit-image 0.25.2,
  quantus 0.6.0, scikit-learn 1.6.1.
- Local (debugging, CE_KL, analysis): Windows, Python 3.13.9, torch 2.11.0+cpu, numpy 2.4.4, pandas 3.0.2.

## Assistant and human involvement
- Claude Opus 5.5 (`claude-opus-5-5`) for the early work; Claude Sonnet 5.5 (`claude-sonnet-5-5`) after the user switched models
  on 2026-11-22, according to session records. Full transcripts are not included.
- User messages: `PROMPTS.md` (56 entries, local user paths redacted; screenshots and attached files not included). Some are
  pasted advice from elsewhere.
- Decisions by the user: datasets; standardisation as primary; unique held-out cases; grid authorisation and freeze; r1 and r2
  choices; reading the estimator paper; image experiment stages 0-3a; all Kaggle runs.

## Known limitations and open items
- Standardisation, dataset variants, own Shapley estimator, assumed target / aggregation / fixed ranking / bandwidth rule.
- The tabular test split has been used many times. The 200 ImageNet evaluation images have now been used; images 101-200 were
  computed twice (ERROR_LOG #46).
- 3 tabular training seeds (one calibration draw for remove-and-retrain); one noise and explanation seed for images.
- Image experiment: the handling of all-zero LIME explanations was added after seeing results; the as-run
  `table3_comparison.csv` is misleading for LIME (ERROR_LOG #45).
- Not done: paper-style temperature scaling on 1,000 cases, tabular robustness, other image models and blur, A1/A2 sensitivity
  analyses, visualisation, the regularised extension (not this track's task).
- Personal identifiers: `exploratory/` run metadata contains local file paths with the Windows user name;
  the `run_info.json` of the resumed image run contains the Kaggle user name (input path). Raw outputs are not edited.
- Some code files have CRLF line endings; hashes in the specs are LF-normalised.
