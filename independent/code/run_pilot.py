"""Pilot runner: one dataset, one training seed, one calibration draw, four calibration conditions.

Usage (Kaggle): see pilot.ipynb.  Local smoke test:  python -I run_pilot.py --synthetic
Outputs results.csv, temps.json, timings.json, checks.json, env.json, config.json, model.pt, cache.npz.
"""
from __future__ import annotations

import json
import math
import os
import platform
import sys
import time

import numpy as np
import torch

import checks as ck
import recalx_core as rc

DEFAULT_CFG = {
    "dataset": "electricity",     # key of recalx_core.DATASETS (OpenML 44120 v12 / 44089 v2; project decision)
    "arff_path": None,            # local ARFF file; None -> download from the pinned OpenML URL
    "verify_remote_meta": True,   # check version/target/md5 against the OpenML API (needs internet)
    "synthetic": False,           # True ONLY for smoke tests; outputs are not reproduction results
    "data_split_seed": 0,
    "cal_share_of_val": 0.5,
    "train_seed": 0,
    "cal_budget": 200,
    "cal_draw_seed": 0,
    "cal_mask_seed": 1000,
    "eval_mask_seed": 2000,
    "B": 10,
    "M_list": [5, 10],            # App B.3 says M=5; main text p.6 says 10 -> both, see SPEC (X)
    "eval_copies": 1,             # one mask per UNIQUE test case per bin; actual counts reported (no duplication)
    "batch_size": 256,
    "check_train_repeat": True,
}


def make_synthetic(n=8000, d=7, seed=0):
    """SYNTHETIC data for smoke tests only."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    w = rng.normal(size=d)
    y = (X @ w + 0.5 * rng.normal(size=n) + 0.8 * X[:, 0] * X[:, 1] > 0).astype(np.int64)
    return X, y


def env_info():
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "torch": torch.__version__,
            "numpy": np.__version__, "cuda": torch.cuda.is_available()}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    try:
        import pandas
        info["pandas"] = pandas.__version__
    except ImportError:
        pass
    return info


def run_pilot(cfg, out_dir="pilot_out"):
    cfg = {**DEFAULT_CFG, **cfg}
    os.makedirs(out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    T = {}
    t_all = time.perf_counter()

    # ---- data
    t = time.perf_counter()
    if cfg["synthetic"]:
        X, y = make_synthetic()
        feats = [f"f{i}" for i in range(X.shape[1])]
    else:
        X, y, classes, feats, prov = rc.load_openml_dataset(cfg["dataset"], cfg["arff_path"],
                                                            cfg["verify_remote_meta"])
        cfg["provenance"] = prov
        cfg["classes"] = [str(c) for c in classes]
    n, d = X.shape
    K = int(y.max()) + 1
    parts = rc.make_partitions(y, cfg["data_split_seed"], cal_share_of_val=cfg["cal_share_of_val"])
    baseline = X[parts["train"]].mean(0)  # feature mean of the training split (App B.3/B.4)
    cfg.update(n_rows=n, n_features=d, n_classes=K, features=feats,
               class_counts=np.bincount(y).tolist(), device=device)
    T["data"] = time.perf_counter() - t

    # ---- train
    model, tinfo = rc.train_mlp(X[parts["train"]], y[parts["train"]], X[parts["model_sel"]], y[parts["model_sel"]],
                                K, cfg["train_seed"], device, cfg["batch_size"])
    T["train"] = tinfo["train_seconds"]
    torch.save({"state_dict": model.state_dict(), "d": d, "K": K, "baseline": baseline, "cfg": cfg},
               os.path.join(out_dir, "model.pt"))
    h_before = rc.param_hash(model)
    results = []

    # ---- fixed evaluation set (shared by every method and every M)
    t = time.perf_counter()
    test = parts["test"]
    copies = cfg["eval_copies"]
    cfg["n_unique_test_cases"] = int(len(test))
    cfg["eval_rows_per_nonempty_bin"] = int(len(test) * copies)
    ev =rc.build_perturbed(test, X, y, baseline, cfg["B"], copies, np.random.default_rng(cfg["eval_mask_seed"]))
    ev_logits = rc.compute_logits(model, ev["x"], device)
    clean_test_logits = rc.compute_logits(model, X[test], device)
    T["eval_logits"] = time.perf_counter() - t

    # ---- calibration draw (shared by all methods)
    cal_ids = rc.draw_calibration_ids(y, parts["cal_pool"], cfg["cal_budget"], cfg["cal_draw_seed"])
    clean_cal_logits = rc.compute_logits(model, X[cal_ids], device)
    check_rows = [ck.check_partitions(parts, cal_ids)]
    temps_out, cache = {}, {}

    for M in cfg["M_list"]:
        t = time.perf_counter()
        pc = rc.build_perturbed(cal_ids, X, y, baseline, cfg["B"], M,
                                np.random.default_rng([cfg["cal_mask_seed"], M]))
        pl = rc.compute_logits(model, pc["x"], device)
        T[f"cal_logits_M{M}"] = time.perf_counter() - t
        cals, T[f"fit_M{M}"] = rc.fit_all_calibrators(clean_cal_logits, y[cal_ids], pl, pc["y"], pc["bin"], cfg["B"])
        t = time.perf_counter()
        for r in rc.evaluate(cals, ev_logits, ev["y"], ev["bin"], cfg["B"]):
            results.append({"M": M, "split": "test_perturbed", **r})
        for r in rc.evaluate(cals, clean_test_logits, y[test], np.zeros(len(test), int), cfg["B"]):
            results.append({"M": M, "split": "test_clean", **r})
        T[f"eval_M{M}"] = time.perf_counter() - t
        temps_out[f"M{M}"] = {k: c.temps.tolist() for k, c in cals.items()}
        temps_out[f"M{M}_empty_bins"] = cals["recalx"].info["empty_bins"]
        cache[f"cal_M{M}_orig_id"], cache[f"cal_M{M}_keep"] = pc["orig_id"], pc["keep"]
        cache[f"cal_M{M}_bin"], cache[f"cal_M{M}_logits"] = pc["bin"], pl
        # per-M checks
        start = len(check_rows)
        check_rows += [ck.check_perturbed_set(pc, X, baseline, cal_ids, M, d, cfg["B"]),
                       ck.check_temperatures(cals),
                       ck.check_probabilities(cals, ev_logits, ev["bin"]),
                       ck.check_argmax_preserved(cals, ev_logits, ev["bin"]),
                       ck.check_one_bin_equals_pooled(pl, pc["y"])]
        # repeatability of masks + fits under the same seeds
        pc2 = rc.build_perturbed(cal_ids, X, y, baseline, cfg["B"], M, np.random.default_rng([cfg["cal_mask_seed"], M]))
        cals2, _ = rc.fit_all_calibrators(clean_cal_logits, y[cal_ids], rc.compute_logits(model, pc2["x"], device),
                                          pc2["y"], pc2["bin"], cfg["B"])
        same = np.array_equal(pc["keep"], pc2["keep"]) and all(
            np.array_equal(cals[k].temps, cals2[k].temps) for k in cals)
        check_rows.append(ck._r(f"repeatable masks and temperatures (M={M})", same))
        if rc.counts_for_bin(0, d, cfg["B"]) == [0]:  # bin 0 = clean copies only -> must equal TS on clean
            a, b = cals["recalx"].temps[0], cals["ts_clean"].temps[0]
            check_rows.append(ck._r("bin-0 ReCalX T equals clean TS when bin 0 holds only lambda=0",
                                    abs(a - b) < 1e-6 * max(1, b), f"{a:.8f} vs {b:.8f}"))
        big = {b_: round(float(t_), 1) for b_, t_ in enumerate(cals["recalx"].temps) if t_ > 1e3}
        check_rows.append(ck._r("DIAGNOSTIC no ReCalX temperature > 1e3 (non-blocking)", not big,
                                f"large T in bins {big}: typical when a bin holds only constant (fully "
                                "perturbed) inputs; T then grows until L-BFGS stops" if big else ""))
        for r in check_rows[start:]:
            r["check"] = f"[M={M}] " + r["check"]

    check_rows.append(ck.check_perturbed_set(ev, X, baseline, test, copies, d, cfg["B"]))
    check_rows.append(ck.check_T1_identity(ev_logits))
    check_rows.append(ck.check_params_unchanged(h_before, rc.param_hash(model)))
    if cfg["check_train_repeat"]:
        t = time.perf_counter()
        m2, _ = rc.train_mlp(X[parts["train"]], y[parts["train"]], X[parts["model_sel"]], y[parts["model_sel"]],
                             K, cfg["train_seed"], device, cfg["batch_size"])
        diff = float(np.abs(rc.compute_logits(m2, X[test], device) - clean_test_logits).max())
        check_rows.append(ck._r("training repeatable under fixed seed (max logit diff)", diff < 1e-4, f"{diff:.2e}"))
        T["train_repeat"] = time.perf_counter() - t
    check_rows += ck.unit_checks()
    T["total"] = time.perf_counter() - t_all

    queries = {"eval_perturbed": int(len(ev["x"])), "eval_clean": int(len(test)),
               **{f"cal_M{M}": int(len(cal_ids) * (1 + M * (cfg["B"] - len(temps_out[f'M{M}_empty_bins']))))
                  for M in cfg["M_list"]}}

    # ---- write
    import pandas as pd
    pd.DataFrame(results).assign(dataset=cfg["dataset"], train_seed=cfg["train_seed"], budget=cfg["cal_budget"],
                                 draw=cfg["cal_draw_seed"], synthetic=cfg["synthetic"]) \
        .to_csv(os.path.join(out_dir, "results.csv"), index=False)
    np.savez_compressed(os.path.join(out_dir, "cache.npz"), cal_ids=cal_ids, eval_orig_id=ev["orig_id"],
                        eval_keep=ev["keep"], eval_bin=ev["bin"], eval_logits=ev_logits,
                        clean_test_logits=clean_test_logits, **{k: v for k, v in parts.items()}, **cache)
    for name, obj in [("temps", temps_out), ("timings", {**T, "queries": queries, "train_info": tinfo}),
                      ("checks", check_rows), ("env", env_info()), ("config", cfg)]:
        with open(os.path.join(out_dir, f"{name}.json"), "w") as f:
            json.dump(obj, f, indent=1, default=str)
    return {"results": results, "checks": check_rows, "timings": T, "temps": temps_out, "queries": queries}


def summarize(out):
    import pandas as pd
    df = pd.DataFrame(out["results"])
    pert = df[df.split == "test_perturbed"]
    agg = pert.groupby(["M", "method"])[["nll", "brier", "ece15"]].agg(["mean", "max"]).round(4)
    n_fail = sum(not c["passed"] for c in out["checks"])
    print(f"checks: {len(out['checks']) - n_fail} passed, {n_fail} FAILED")
    for c in out["checks"]:
        if not c["passed"]:
            print("  FAIL:", c["check"], c["detail"])
    print("\nAVG/MAX over non-empty bins (supplementary metrics; NOT the paper's CE_KL):")
    print(agg.to_string())
    print("\ntimings (s):", {k: round(v, 2) for k, v in out["timings"].items()})
    print("model queries:", out["queries"])
    return agg


if __name__ == "__main__":
    if "--synthetic" in sys.argv:
        print("=== SYNTHETIC SMOKE TEST: not a reproduction result ===")
        summarize(run_pilot({"synthetic": True, "dataset": "SYNTHETIC"}, out_dir="smoke_out"))
