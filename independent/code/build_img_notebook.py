"""Builds img_pilot.ipynb (self-contained; modules via %%writefile)."""
import json

mods = ("recalx_core.py", "img_robust.py")
src = {f: open(f, encoding="utf-8").read() for f in mods}


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}


cells = [
    md("# ReCalX paper-only track: ImageNet robustness PILOT (DenseNet121, zero baseline)\n\n"
       "Protocol `SPEC_IMG_r0.md` (stages 0–3a). This notebook is **stage 1**: calibration, checks, 5 pilot images, speed and "
       "library defaults. The 200 evaluation images are not touched.\n\n"
       "**Before running (Kaggle):**\n"
       "1. Join the competition *ImageNet Object Localization Challenge* (you accept its rules) and add its data to the notebook.\n"
       "2. Accelerator: **GPU T4**. Internet: **ON** (pretrained weights; Captum / Quantus if missing).\n"
       "3. Run all. Expected well under half an hour (estimate, not measured). Send back `img_out.zip`."),
    md("## Libraries (installed without dependencies, so nothing preinstalled is changed)"),
    code("import importlib.util, subprocess, sys\n"
         "for pkg, mod in (('captum', 'captum'), ('quantus', 'quantus')):\n"
         "    if importlib.util.find_spec(mod) is None:\n"
         "        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', pkg])\n"
         "for mod in ('torch', 'torchvision', 'captum', 'skimage', 'sklearn'):\n"
         "    m = importlib.import_module(mod); print(mod, m.__version__)\n"
         "import torch\nassert torch.cuda.is_available(), 'Turn the GPU accelerator on'\nprint(torch.cuda.get_device_name(0))"),
    *[code(f"%%writefile {f}\n" + src[f]) for f in mods],
    md("## Library defaults (read and saved)"),
    code("import os, importlib, recalx_core, img_robust as ir\n"
         "for m in (recalx_core, ir): importlib.reload(m)\n"
         "OUT = '/kaggle/working/img_out'\nos.makedirs(OUT, exist_ok=True)\n"
         "ir.library_info(OUT + '/library_info.txt')"),
    md("## Pilot run (do not change the protocol parameters)"),
    code("R = ir.run(dict(stage='pilot'), out_dir=OUT)"),
    md("## Checks and speed (metric values are saved to files; the primary variant is chosen from library source in stage 2)"),
    code("import pandas as pd, json\n"
         "print(pd.DataFrame(R['checks']).to_string(index=False))\n"
         "print(pd.read_csv(OUT + '/timing_per_image.csv').round(2).to_string(index=False))\n"
         "i = R['info']; print(json.dumps({k: i.get(k) for k in ('throughput', 'projected_hours_3a', 'calibration_seconds', 'clean_acc_cal', 'temps', 'env')}, indent=1))"),
    code("import shutil\nshutil.make_archive('/kaggle/working/img_out', 'zip', OUT)\nprint('download /kaggle/working/img_out.zip')"),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
      "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
json.dump(nb, open("../notebooks/img_pilot.ipynb", "w", encoding="utf-8"), indent=1)
print("wrote img_pilot.ipynb")
