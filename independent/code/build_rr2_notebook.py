"""Builds rr2.ipynb (self-contained: modules via %%writefile; six frozen bases and the r1 results embedded)."""
import base64
import hashlib
import io
import json
import zipfile

mods = ("recalx_core.py", "checks.py", "run_pilot.py", "run_grid.py", "remove_retrain.py", "remove_retrain2.py")
src = {f: open(f, encoding="utf-8").read() for f in mods}

buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
    for ds in ("electricity", "credit"):
        for s in (0, 1, 2):
            z.write(f"rr2_frozen/rr2_base_{ds}_s{s}.npz", f"rr2_base_{ds}_s{s}.npz")
    z.write("../results/kaggle_rr_pilot_electricity/retrain_results.csv", "r1_retrain_results.csv")
payload = buf.getvalue()
b64 = base64.b64encode(payload).decode()
md5 = hashlib.md5(payload).hexdigest()


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}


cells = [
    md("# ReCalX paper-only track: remove-and-retrain r2 (Electricity and Credit)\n\n"
       "Protocol `SPEC_RR_r2.md`, frozen 2026-11-29. **Designed after observing the r1 pilot**; the test split has been used "
       "before, so this is not an untouched evaluation.\n\n"
       "* Six frozen base models (2 datasets × base seeds 0,1,2) with ReCalX (budget 200, draw 0, M 5).\n"
       "* One fixed global ranking per base model and predictor (1000 training samples, sampled Shapley, mean |φ|); "
       "nested removal of the top 1–5; retraining seeds 0/123/456; no-removal and 5 random sets per size.\n"
       "* The 13 r1 feature sets are imported after a determinism check.\n\n"
       "CPU is enough. Expected about 25–35 minutes. Internet ON, or attach `electricity.arff` and `credit.arff` and set `ARFF_DIR`."),
    *[code(f"%%writefile {f}\n" + src[f]) for f in mods],
    md("## Frozen inputs (embedded; md5 checked)"),
    code("import base64, hashlib, io, zipfile\n"
         f"B64 = '{b64}'\n"
         "raw = base64.b64decode(B64)\n"
         f"assert hashlib.md5(raw).hexdigest() == '{md5}', 'embedded inputs corrupted'\n"
         "zipfile.ZipFile(io.BytesIO(raw)).extractall('.')\nprint('frozen bases and r1 results ok')"),
    md("## Configure (do not change the protocol parameters)"),
    code("ARFF_DIR = None          # e.g. '/kaggle/input/<your-dataset>' if Internet is OFF\n"
         "IMPORT_R1 = True         # set False ONLY if the r1 determinism check fails (and report it)\n"
         "import importlib, recalx_core, checks, run_pilot, run_grid, remove_retrain, remove_retrain2 as rr2\n"
         "for m in (recalx_core, checks, run_pilot, run_grid, remove_retrain, rr2): importlib.reload(m)\n"
         "import pandas as pd\npd.set_option('display.width', 250); pd.set_option('display.max_rows', 300)\n"
         "OUT = '/kaggle/working/rr2_out'"),
    md("## Stage A: plan (training samples only; no test access)"),
    code("S = rr2.plan(dict(arff_dir=ARFF_DIR, verify_remote_meta=ARFF_DIR is None, import_r1=IMPORT_R1), out_dir=OUT)"),
    code("g = pd.read_csv(OUT + '/global_importance.csv')\n"
         "print(g.sort_values('rank').groupby(['dataset','base_seed','predictor']).feature.apply(lambda s: ' > '.join(s)).to_string())\n"
         "e = pd.read_csv(OUT + '/estimator_check.csv')\n"
         "print(e[['dataset','base_seed','predictor','n_perms','mean_abs_err','rel_mean_abs_err','tau_sampled_vs_exact_subset',"
         "'tau_primary1000_vs_exact_subset']].to_string(index=False))"),
    md("## Stage B: retrain, then the single final test evaluation"),
    code("T = rr2.execute(S)"),
    md("## Results"),
    code("print(T['across_bases'].round(4).to_string(index=False))\n"
         "print(T['primary_contrast'][['dataset','base_seed','k','project_level','identical_sets','D_mean','n_seeds_positive',"
         "'removed_uncalibrated','removed_recalx']].round(4).to_string(index=False))"),
    code("print(T['delta_vs_none'].round(4).to_string(index=False))\n"
         "print(T['variance_description'].round(4).to_string(index=False))\n"
         "print(pd.read_csv(OUT + '/bootstrap_topk.csv').round(3).to_string(index=False))\n"
         "print(pd.read_csv(OUT + '/timings.csv').to_string(index=False))"),
    code("import shutil\nshutil.make_archive('/kaggle/working/rr2_out', 'zip', OUT)\nprint('download /kaggle/working/rr2_out.zip')"),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
      "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
json.dump(nb, open("../notebooks/rr2.ipynb", "w", encoding="utf-8"), indent=1)
print("wrote rr2.ipynb; payload md5", md5)
