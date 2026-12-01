# Paper-only ReCalX reimplementation

Independent, LLM-assisted reimplementation of ReCalX (Decker, Tresp, Buettner, NeurIPS 2025) from the main paper and
appendix. Exceptions to the allowed sources and the isolation statement: `docs/records/ARCHIVE_README_v3.md`.

## Layout
| Folder | Contents |
|---|---|
| `code/` | modules, notebook builders, analysis scripts, frozen base models |
| `notebooks/` | self-contained Kaggle notebooks (upload and run) |
| `docs/specs/` | protocols and assumptions |
| `docs/reports/` | result summaries |
| `docs/records/` | error log, test-set history, isolation audit, comparison template, archive description |
| `results/` | tables, logs and plots from the runs |

## Where to start
| Topic | Notebook | Spec (`docs/specs/`) | Report (`docs/reports/`) |
|---|---|---|---|
| Calibration grid | `grid.ipynb` | `SPEC_v0.md` | `RESULTS_SUMMARY.md` |
| Remove-and-retrain | `rr_pilot.ipynb`, `rr2.ipynb` | `SPEC_RR_v0.md`, `SPEC_RR_r2.md` | `RR_RESULTS_SUMMARY.md`, `RR2_RESULTS.md` |
| Post-hoc CE_KL | (`code/cekl.py`) | `SPEC_CEKL_r0.md` | `CEKL_RESULTS.md` |
| ImageNet robustness | `img_pilot.ipynb`, `img_3a.ipynb` | `SPEC_IMG_r0.md` | `IMG_RESULTS.md` |

## Running
- Experiments were run in user-operated Kaggle notebooks; environment versions are in the run metadata and the archive description.
- Local scripts are run from inside `code/`, for example `python analyze_rr2.py ../results/rr2`.
- Data: OpenML 44120 v12 (Electricity) and 44089 v2 (Credit), checked by md5 in `code/recalx_core.py`. ImageNet is not included.

## Differences from the frozen archive (v3)
- Files are arranged in folders; documents still refer to each other by file name only, and to paths of the flat layout.
- Path strings only were changed in: the five `build_*notebook.py`, `analyze_img.py`, `cekl.py`, `cekl_summary.py`.
  Code hashes of these files therefore differ from the archive manifest.
- `ARCHIVE_README.md` (v1, v2) and `verify_archive.py` are omitted; the local `diagnostics/` is `results/diagnostics_local/`.
- `build_img_notebook.py` now embeds `img_robust.py` (the later version). The shipped `img_pilot.ipynb` holds the code that ran the pilot (`img_robust_pilot.py`), so do not regenerate it.

## Not in this repository
Model weights and arrays under `results/` (`.pt`, `.npz`), per-image outputs, exploratory runs, prompts and the frozen
archive zips are kept locally. `cekl.py` (real data) and `analyze_img.py` need those files and do not run from this folder alone.
