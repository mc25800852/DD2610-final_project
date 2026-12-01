"""Stage 4 analysis of the ImageNet robustness run (3a). Reads results/img3a (+ img3a_b1); writes analysis CSVs there.
The run code (img_robust.py) is imported unchanged. Handling of undefined (zero-reference) cases was decided AFTER the
results were seen: the as-run numbers are reproduced and kept, the common-subset numbers are added next to them."""
import glob, json, os, shutil, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import img_robust as ir

R, B1, PIL = "../results/img3a", "../results/img3a_b1", "../results/imgp"
out = os.path.join(R, "analysis")
os.makedirs(out, exist_ok=True)
info = json.load(open(os.path.join(R, "run_info.json")))
cfg = info["config"]
files = sorted(glob.glob(os.path.join(R, "images", "*.npz")))
names = [os.path.basename(f)[:-4] for f in files]

# 1. provenance and integrity
split, split1 = (json.load(open(os.path.join(p, "image_split.json"))) for p in (R, B1))
print("split keys", {k: len(v) if hasattr(v, "__len__") else v for k, v in split.items()})
ev = [str(s) for s in split["eval"]] if "eval" in split else [str(s) for s in split["evaluation"]]
ev1 = [str(s) for s in split1.get("eval", split1.get("evaluation"))]
assert len(ev) == 200 and sorted(ev) == names and ev[:100] == ev1, "evaluation split mismatch"
others = {str(s) for k, v in split.items() if k not in ("eval", "evaluation") and isinstance(v, list) for s in v}
assert not others & set(ev), "evaluation images overlap calibration / pilot"
b1 = sorted(glob.glob(os.path.join(B1, "images", "*.npz")))
bad = 0
for f in b1:
    a, b = np.load(f), np.load(os.path.join(R, "images", os.path.basename(f)))
    bad += a.files != b.files or any(not np.array_equal(a[k], b[k]) for k in a.files)
print(f"batch-1 files {len(b1)}, differing from the final folder: {bad}")
assert sorted(os.path.basename(f)[:-4] for f in b1) == sorted(ev1) and bad == 0
t1, t2 = (pd.read_csv(os.path.join(p, "timing_per_image.csv")) for p in (B1, R))
assert list(t1.image) == ev[:100] and list(t2.image) == ev[100:], "timing rows do not match the two batches"
timing = pd.concat([t1, t2])
print("images computed: batch 1 =", len(t1), " batch 2 =", len(t2), " class-change share (mean, max)",
      timing.class_change_share.mean(), timing.class_change_share.max())
print("segments d: min/median/max", timing.d.min(), timing.d.median(), timing.d.max())

# 2. recompute every metric locally and compare with the Kaggle files
tmp = tempfile.mkdtemp()
shutil.copytree(os.path.join(R, "images"), os.path.join(tmp, "images"))
df, summ, paired = ir.metrics(tmp, cfg)
tab = ir.table3_compare(tmp, df, paired)
for name, key in (("metrics_per_image.csv", ["variant", "mode", "method", "predictor", "image"]),
                  ("table3_comparison.csv", ["seed_mode", "stat", "method"])):
    a = pd.read_csv(os.path.join(R, name)).sort_values(key).reset_index(drop=True)
    b = pd.read_csv(os.path.join(tmp, name)).sort_values(key).reset_index(drop=True)
    num = a.select_dtypes("number").columns
    assert a[key].equals(b[key]) and np.array_equal(a[num].isna(), b[num].isna())
    err = np.nanmax(np.abs(a[num].to_numpy() - b[num].to_numpy()) / np.maximum(1, np.abs(a[num].to_numpy())))
    print(f"{name}: local recomputation, max relative difference {err:.1e}")
    assert err < 1e-9
shutil.rmtree(tmp)

# 3. all-zero explanations
rows = []
for f in files:
    z = np.load(f)
    for method in cfg["methods"]:
        for p in ir.PREDICTORS:
            for mode in cfg["seed_modes"]:
                zero = (z[f"phi_{mode}_{method}_{p}"] == 0).all(1)
                rows.append((os.path.basename(f)[:-4], method, p, mode, bool(zero[0]), int(zero[1:].sum()),
                             bool((z[f"floor_{method}_{p}"] == 0).all())))
zr = pd.DataFrame(rows, columns=["image", "method", "predictor", "mode", "clean_zero", "n_noisy_zero", "repeat_zero"])
zs = zr.groupby(["mode", "method", "predictor"]).agg(images_clean_zero=("clean_zero", "sum"),
                                                    noisy_zero_share=("n_noisy_zero", lambda s: s.sum() / (50 * len(s))),
                                                    images_repeat_zero=("repeat_zero", "sum")).reset_index()
zs.to_csv(os.path.join(out, "zero_explanations.csv"), index=False)
print("\nALL-ZERO EXPLANATIONS\n", zs.round(3).to_string(index=False))


# 4. paired comparison on the images where the value is defined for BOTH predictors
def compare(g, stat):
    w = g.pivot(index="image", columns="predictor", values=stat)
    c = w.dropna()
    diff = (c.recalx - c.uncalibrated).to_numpy()
    boot = np.random.default_rng(1).choice(diff, (2000, len(diff))).mean(1)
    return {"n_all": len(w), "n_both_defined": len(c), "undefined_uncal": int(w.uncalibrated.isna().sum()),
            "undefined_recalx": int(w.recalx.isna().sum()), "uncal": c.uncalibrated.mean(), "recalx": c.recalx.mean(),
            "diff": diff.mean(), "lo": np.quantile(boot, 0.025), "hi": np.quantile(boot, 0.975),
            "median_diff": np.median(diff), "share_lower": (diff < 0).mean(), "share_higher": (diff > 0).mean(),
            "median_uncal": c.uncalibrated.median(), "median_recalx": c.recalx.median()}


rows = []
for (variant, mode, method), g in df.groupby(["variant", "mode", "method"]):
    for stat in ("S_AVG", "S_MAX"):
        if mode == "floor_repeat" and stat == "S_MAX":
            continue                                                  # one repeat: identical to S_AVG
        rows.append({"variant": variant, "mode": mode, "method": method, "stat": stat, **compare(g, stat)})
cs = pd.DataFrame(rows)
cs.to_csv(os.path.join(out, "common_subset.csv"), index=False)
pd.set_option("display.width", 250)
print("\nPRIMARY VARIANT, both-defined images\n",
      cs[cs.variant == ir.PRIMARY].drop(columns="variant").round(3).to_string(index=False))
print("\nOTHER VARIANTS (shared + independent)\n",
      cs[(cs.variant != ir.PRIMARY) & (cs["mode"] != "floor_repeat")][
          ["variant", "mode", "method", "stat", "n_both_defined", "uncal", "recalx", "diff", "lo", "hi", "share_lower"]
      ].to_string(index=False, float_format=lambda v: f"{v:.4g}"))

# 5. secondary check: halves (batch 1 / batch 2) for the primary variant
half = []
for label, ids in (("images 1-100", ev[:100]), ("images 101-200", ev[100:])):
    for (mode, method), g in df[(df.variant == ir.PRIMARY) & df.image.isin(ids) & (df["mode"] != "floor_repeat")].groupby(["mode", "method"]):
        for stat in ("S_AVG", "S_MAX"):
            half.append({"part": label, "mode": mode, "method": method, "stat": stat, **compare(g, stat)})
h = pd.DataFrame(half)
h.to_csv(os.path.join(out, "halves.csv"), index=False)
print("\nHALVES\n", h[["part", "mode", "method", "stat", "n_both_defined", "uncal", "recalx", "diff", "share_lower"]].round(3).to_string(index=False))
print("\ncalibration:\n", pd.read_csv(os.path.join(R, "calibration.csv")).round(3).to_string(index=False))
