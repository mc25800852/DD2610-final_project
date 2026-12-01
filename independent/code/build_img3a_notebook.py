"""Builds img_3a.ipynb (stage 3a: 200 evaluation images). The pilot notebook is left as it was run."""
import json

mods = ("recalx_core.py", "img_robust.py")
src = {f: open(f, encoding="utf-8").read() for f in mods}
temps = json.load(open("../results/imgp/run_info.json"))["temps"]


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}


cells = [
    md("# ReCalX paper-only track: ImageNet robustness, stage 3a (DenseNet121, zero baseline, 200 images)\n\n"
       "Protocol `SPEC_IMG_r0.md` with stage-2 decisions r1: primary metric = Quantus definition "
       "‖φ(x) − φ(x+ε)‖ / ‖φ(x)‖ on pixel attributions (V5); all other variants are also saved. "
       "Seeds: shared (primary) and, for LIME and KernelSHAP, independent (secondary, r2). "
       "**Partial reproduction of Table 3** (one model, one perturbation).\n\n"
       "**Before running (Kaggle):** add the competition data *ImageNet Object Localization Challenge*; accelerator **GPU T4**; "
       "Internet **ON**. Use **Save Version → Save & Run All** (about 4 to 4.5 hours estimated from the pilot; it keeps running with "
       "the browser closed). Download `img_3a.zip` from the version's Output tab."),
    code("import importlib.util, subprocess, sys\n"
         "for pkg, mod in (('captum', 'captum'), ('quantus', 'quantus')):\n"
         "    if importlib.util.find_spec(mod) is None:\n"
         "        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', pkg])\n"
         "for mod in ('torch', 'torchvision', 'captum', 'skimage', 'sklearn'):\n"
         "    m = importlib.import_module(mod); print(mod, m.__version__)\n"
         "import torch\nassert torch.cuda.is_available(), 'Turn the GPU accelerator on'\nprint(torch.cuda.get_device_name(0))"),
    *[code(f"%%writefile {f}\n" + src[f]) for f in mods],
    md("## Run (do not change the protocol parameters)\n`RESUME_FROM`: only after an interrupted run, a folder containing its "
       "`images/*.npz`."),
    code("import importlib, recalx_core, img_robust as ir\n"
         "for m in (recalx_core, ir): importlib.reload(m)\n"
         "OUT = '/kaggle/working/img_3a'\nRESUME_FROM = None\n"
         f"PILOT_TEMPS = {temps}\n"
         "R = ir.run(dict(stage='3a', expected_temps=PILOT_TEMPS, resume_from=RESUME_FROM), out_dir=OUT)"),
    md("## Results (primary variant, next to Table 3)"),
    code("import pandas as pd, json\npd.set_option('display.width', 250)\n"
         "print(pd.DataFrame(R['checks']).to_string(index=False))\n"
         "print(pd.read_csv(OUT + '/table3_comparison.csv').round(3).to_string(index=False))\n"
         "t = pd.read_csv(OUT + '/timing_per_image.csv'); print('images', len(t), 'mean class-change share', t.class_change_share.mean())\n"
         "print(json.dumps(R['info']['env'], indent=1), R['info']['total_seconds'] / 3600, 'hours')"),
    code("import shutil\nshutil.make_archive('/kaggle/working/img_3a', 'zip', OUT)\nprint('output: /kaggle/working/img_3a.zip')"),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
      "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
json.dump(nb, open("../notebooks/img_3a.ipynb", "w", encoding="utf-8"), indent=1)
print("wrote img_3a.ipynb")
