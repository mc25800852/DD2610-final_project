"""Builds rr_pilot.ipynb (self-contained: modules via %%writefile, frozen base embedded as base64).
Separate from build_notebook.py so the frozen grid.ipynb is not regenerated."""
import base64
import hashlib
import json

mods = ("recalx_core.py", "checks.py", "run_pilot.py", "run_grid.py", "remove_retrain.py")
src = {f: open(f, encoding="utf-8").read() for f in mods}
frozen = open("rr_frozen_electricity_seed0.npz", "rb").read()
b64 = base64.b64encode(frozen).decode()
md5 = hashlib.md5(frozen).hexdigest()


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}


cells = [
    md("# ReCalX paper-only track: remove-and-retrain PILOT (Electricity)\n\n"
       "Spec: `SPEC_RR_v0.md`. Sources: the main paper and appendix only (App B.4), plus our own frozen r3 code.\n\n"
       "* Frozen base classifier: Kaggle primary grid, Electricity, base training seed 0 (standardised). "
       "Frozen ReCalX configuration: budget 200, draw 0, M 5. Both are embedded below and verified before use.\n"
       "* Global rankings: sampled Shapley on 1000 **training** samples. Uncalibrated and ReCalX share the same "
       "coalitions and model queries.\n"
       "* Explained output (A1): for each original, unperturbed sample the target class is fixed to the "
       "uncalibrated model's predicted class. It is kept for every coalition and both predictors and never recomputed.\n"
       "* Local → global (A2, documented assumption): mean |Shapley value|; signed means are kept as diagnostics only.\n"
       "* Estimator check before retraining: 64-permutation estimates vs exact Shapley on 200 preselected training "
       "samples (attribution errors, ranking agreement). It is diagnostic only; the estimator and budget are fixed.\n"
       "* Removal: **1/7 and 3/7 features** (nominal 20% / 40%, round half up), plus matched-size random sets "
       "(5 per size) and no removal. Each condition is retrained from scratch with retraining seeds 0, 123, 456 "
       "(base-classifier seed = 0, a separate role).\n"
       "* Explanation time and retraining time are recorded separately (`timings.csv`).\n"
       "* The test split is used only in the final evaluation stage. It was already used in the calibration grid, "
       "but no retraining test result had been seen before this protocol was frozen.\n\n"
       "Runtime estimate: about 7–10 min on CPU; no GPU needed. Internet ON, or attach `electricity.arff` and set `ARFF_DIR`."),
    *[code(f"%%writefile {f}\n" + src[f]) for f in mods],
    md("## Frozen base (embedded; md5 checked)"),
    code("import base64, hashlib\n"
         f"B64 = '{b64}'\n"
         "raw = base64.b64decode(B64)\n"
         f"assert hashlib.md5(raw).hexdigest() == '{md5}', 'frozen base corrupted'\n"
         "open('rr_frozen_electricity_seed0.npz', 'wb').write(raw)\nprint('frozen base ok')"),
    md("## Configure (do not change the protocol parameters)"),
    code("ARFF_DIR = None          # e.g. '/kaggle/input/<your-dataset>' if Internet is OFF\n"
         "VERIFY_META = ARFF_DIR is None\n"
         "import importlib, recalx_core, checks, run_pilot, run_grid, remove_retrain as rr\n"
         "for m in (recalx_core, checks, run_pilot, run_grid, rr): importlib.reload(m)"),
    md("## Run"),
    code("out = rr.run(dict(arff_dir=ARFF_DIR, verify_remote_meta=VERIFY_META), out_dir='/kaggle/working/rr_out')\n"
         "import pandas as pd\npd.set_option('display.width', 250)\n"
         "print(pd.DataFrame(out['checks']).to_string())"),
    md("## Outputs to send back"),
    code("print(pd.read_csv('/kaggle/working/rr_out/estimator_check.csv').T.to_string())\n"
         "print(pd.read_csv('/kaggle/working/rr_out/selected_sets.csv').to_string())\n"
         "print(out['paired'].round(4).to_string())\n"
         "print(pd.read_csv('/kaggle/working/rr_out/timings.csv').to_string())\n"
         "import shutil\nshutil.make_archive('/kaggle/working/rr_out', 'zip', '/kaggle/working/rr_out')\n"
         "print('download /kaggle/working/rr_out.zip')"),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
      "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
json.dump(nb, open("../notebooks/rr_pilot.ipynb", "w", encoding="utf-8"), indent=1)
print("wrote rr_pilot.ipynb")
