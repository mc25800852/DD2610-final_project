# ReCalX: experiment code and final results

This branch keeps runnable code, required inputs, completed measurements and one final team-aligned report. Intermediate outputs, duplicate code snapshots, old reports and learning materials have been removed. Original measured values have not been changed.

| Directory | Code and inputs | Final results |
| --- | --- | --- |
| `extension/` | Shrinkage calibration, simulation, Electricity experiment and theoretical derivations | `extension/results/` |
| `stability/` | `source/` and frozen calibration/explanation arrays in `inputs/` | `stability/results/` |
| `reproduction/` | Pinned upstream code in `author_code/`, execution scripts in `runner/` | `reproduction/results/` |
| `reports/extension/` | Editable LaTeX and required figures | [Final report](reports/extension/Extension_Integrated_Report.pdf) |

## Team reproduction references

The project-level reproduction tracks are [the independent implementation](https://github.com/mc25800852/DD2610-final_project/tree/9747e077856959a2d465f68ab20b20f8290cba7a/independent) and [the author-code reproduction](https://github.com/mc25800852/DD2610-final_project/tree/5023ff38c9bd9cba1a80fd1e9b4f18e19da158da). They remain on their respective branches. Selected teammate final-result evidence used by this report is preserved under `reports/extension/evidence/team_independent/`, with pinned links and hashes in `TEAM_SOURCE_MANIFEST.json`.

The `reproduction/` run here is the earlier standalone author-code execution. The extension's own unregularized fits are necessary same-model, same-split controls. Teammate CE_KL and extension NLL use different protocols and must not be compared numerically. The extension itself covers Electricity only; Credit and ImageNet belong to the teammate reproduction.

## Run in Google Colab

From the repository root, install the dependencies:

```bash
pip install -r requirements.txt
```

Run the extension with a T4 when available:

```bash
python extension/run_experiments.py --out artifacts/extension
```

Run the fixed-lambda stability experiment on saved inputs (CPU is sufficient):

```bash
python stability/source/stability.py --inputs stability/inputs --out artifacts/stability/results --repeats 40
```

Run the original author notebook in a separate directory so committed results remain intact:

```bash
cp -R reproduction /content/reproduction_run
python /content/reproduction_run/runner/reproduce.py
```

## Interpretation and integrity

Each results directory contains final CSV/JSON measurements, figures, validation checks and the actual environment. `SHA256SUMS.json` now inventories the retained final snapshot after cleanup, rather than the original larger delivery archive. Input caches, split/case IDs, model checkpoints and the upstream source manifest are retained for reproducibility. The vendored upstream files are unchanged at revision `222807cbcebb19603b3ae9150675a94ebc8b871b`; their original [licence](reproduction/author_code/LICENCE) is preserved. Reference: [ReCalX paper](https://arxiv.org/abs/2511.10439).

Calibration gains are small in the extension and fidelity does not improve. The strong fixed-target stability reduction consumes 500 additional anchor labels. Fixed-positive-lambda guarantees do not automatically cover CV selection. The final report distinguishes these limits and the teammate protocols.
