# Shrinkage extension

`calibration.py` implements inverse-temperature shrinkage and original-case grouped CV; `synthetic.py` runs oracle simulations; `tabular.py` trains Electricity support models and computes exact Shapley/deletion comparisons; `report.py` derives summaries and figures. `THEORY.md` contains derivations and assumptions.

From the repository root in Colab: `python extension/run_experiments.py --out artifacts/extension`.

Completed outputs are in `results/`: final CSV/JSON measurements, figures, checkpoints and reproducibility inputs. The canonical final interpretation is [the team-aligned report](../reports/extension/Extension_Integrated_Report.pdf). The unregularized ReCalX control shares this experiment's classifier, data and masks; it is not numerically interchangeable with teammate reproduction scores.
