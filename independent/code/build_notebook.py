"""Builds pilot.ipynb (self-contained: the modules are written with %%writefile)."""
import json

src = {f: open(f, encoding="utf-8").read() for f in ("recalx_core.py", "checks.py", "run_pilot.py")}


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}


cells = [
    md("# ReCalX — paper-only independent reimplementation: PILOT\n\n"
       "Sources: main paper + official appendix only. No author code. Spec: `SPEC_v0.md` (r1).\n\n"
       "This pilot is for debugging and timing: Electricity, 1 training seed, 200 calibration cases, "
       "4 calibration conditions, M ∈ {5, 10}.\n\n"
       "**The metrics reported (NLL, Brier, ECE) are supplementary. They are NOT the paper's CE_KL estimator, "
       "which is not reproduced in this track.**"),
    code("%%writefile recalx_core.py\n" + src["recalx_core.py"]),
    code("%%writefile checks.py\n" + src["checks.py"]),
    code("%%writefile run_pilot.py\n" + src["run_pilot.py"]),
    md("## Configure\nElectricity = OpenML 44120 v12 (project decision; not confirmed by the authors). "
       "With Kaggle **Internet ON**, leave `arff_path=None` and the pinned ARFF is downloaded and md5-verified against "
       "OpenML metadata. Offline: attach `electricity.arff` as a Kaggle dataset, set `arff_path`, and set "
       "`verify_remote_meta=False` (the pinned md5 is still checked)."),
    code("CFG = dict(\n    dataset='electricity',\n    arff_path=None,\n    verify_remote_meta=True,\n"
         "    train_seed=0, cal_budget=200, cal_draw_seed=0,\n)"),
    md("## Run pilot"),
    code("import importlib, recalx_core, checks, run_pilot as rp\n"
         "for m in (recalx_core, checks, rp): importlib.reload(m)\n"
         "out = rp.run_pilot(CFG, out_dir='/kaggle/working/pilot_out')\nagg = rp.summarize(out)"),
    md("## Logs to send back"),
    code("import pandas as pd, json\n"
         "print(json.dumps({k: v for k, v in json.load(open('/kaggle/working/pilot_out/config.json')).items() if k != 'features'}, indent=1))\n"
         "print(json.dumps(json.load(open('/kaggle/working/pilot_out/env.json')), indent=1))\n"
         "print(pd.DataFrame(out['checks']).to_string())\n"
         "print(json.dumps(out['temps'], indent=1))\n"
         "df = pd.DataFrame(out['results'])\n"
         "print(df[df.split=='test_perturbed'].pivot_table(index=['M','bin'], columns='method', values='nll').round(4).to_string())"),
    code("import shutil\nshutil.make_archive('/kaggle/working/pilot_out', 'zip', '/kaggle/working/pilot_out')\nprint('download /kaggle/working/pilot_out.zip')"),
]
def write(cells, path):
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
          "nbformat": 4, "nbformat_minor": 5}
    for c in nb["cells"]:
        c["source"] = c["source"].splitlines(keepends=True)
    json.dump(nb, open(path, "w", encoding="utf-8"), indent=1)
    print("wrote", path)


src.update({f: open(f, encoding="utf-8").read() for f in ("run_grid.py", "analyze_grid.py", "diagnose_training.py")})
grid_cells = [
    md("# ReCalX — paper-only independent reimplementation: CONTROLLED GRID\n\n"
       "Electricity (OpenML 44120 v12) and Credit (44089 v2) × train seeds {0,1,2} × budgets {50,200,500} × "
       "draws {0,1,2} × M {5,10}; 4 calibration conditions. Design frozen 2026-11-21 (SPEC_v0.md §7).\n\n"
       "* **PRIMARY:** train-split z-score standardisation. This is a project deviation from App B.1 ('no further "
       "preprocessing'); see ERROR_LOG #12–13.\n"
       "* **DIAGNOSTIC:** the raw-feature grid, kept as a reproduction diagnostic. It is not the primary result.\n\n"
       "**Metrics are supplementary (NLL, Brier, ECE15). The paper's CE_KL estimator is NOT reproduced.** "
       "The test split was already used in exploratory local debug runs, so this is **not an untouched evaluation**.\n\n"
       "Runtime: about 3–5 min on CPU; no GPU needed. Internet ON (or attach the ARFF files and set `ARFF_DIR`)."),
    *[code(f"%%writefile {f}\n" + src[f]) for f in
      ("recalx_core.py", "checks.py", "run_pilot.py", "run_grid.py", "analyze_grid.py", "diagnose_training.py")],
    md("## Configure (do not change the design parameters)"),
    code("ARFF_DIR = None          # e.g. '/kaggle/input/<your-dataset>' if Internet is OFF\n"
         "VERIFY_META = ARFF_DIR is None   # OpenML metadata check needs Internet; pinned md5 is always checked\n"
         "import importlib, recalx_core, checks, run_pilot, run_grid, analyze_grid, diagnose_training\n"
         "for m in (recalx_core, checks, run_pilot, run_grid, analyze_grid, diagnose_training): importlib.reload(m)"),
    md("## 1. PRIMARY grid (standardised)"),
    code("meta = run_grid.run_grid(dict(standardize=True, arff_dir=ARFF_DIR, verify_remote_meta=VERIFY_META),\n"
         "                         out_dir='/kaggle/working/grid_out')\nanalyze_grid.main('/kaggle/working/grid_out')"),
    md("## 2. DIAGNOSTIC grid (raw features, as literally described in App B.1)"),
    code("meta_raw = run_grid.run_grid(dict(standardize=False, arff_dir=ARFF_DIR, verify_remote_meta=VERIFY_META),\n"
         "                             out_dir='/kaggle/working/grid_out_raw_diag')\n"
         "analyze_grid.main('/kaggle/working/grid_out_raw_diag')"),
    md("## 3. Training diagnostics (train + model-selection partitions only)"),
    code("_ = diagnose_training.main(ARFF_DIR, '/kaggle/working/diagnostics')\n"
         "import json\nR = json.load(open('/kaggle/working/diagnostics/training_diagnostics.json'))\n"
         "for ds, r in R.items():\n"
         "    print(ds, 'prior CE', round(r['constant_prior_model_sel_ce'], 4), 'diag preserves weights', r['diag_flag_preserves_weights'])\n"
         "    for n, run in r['runs'].items():\n"
         "        print('  ', n, 'epochs', run['epochs_run'], 'best val CE', round(run['best_val_loss'], 4))"),
    md("## 4. Package outputs"),
    code("import shutil\nfor d in ('grid_out', 'grid_out_raw_diag', 'diagnostics'):\n"
         "    shutil.make_archive(f'/kaggle/working/{d}', 'zip', f'/kaggle/working/{d}')\n"
         "print('download grid_out.zip, grid_out_raw_diag.zip, diagnostics.zip from /kaggle/working')"),
]
write(grid_cells, "../notebooks/grid.ipynb")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
      "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
json.dump(nb, open("../notebooks/pilot.ipynb", "w", encoding="utf-8"), indent=1)
print("wrote pilot.ipynb")
