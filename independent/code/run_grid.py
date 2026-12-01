"""Controlled experiment grid (paper-only track).

Design (fixed BEFORE looking at grid test outcomes; see SPEC_v0.md §7):
  datasets x train seeds x calibration budgets x calibration draws x M, four calibration conditions.
Matching:
  - partitions and the training-mean baseline are fixed per dataset (data_split_seed)
  - evaluation masks are fixed per dataset (eval_mask_seed): identical for every seed/budget/draw/M/method
  - calibration case IDs depend only on (dataset, budget, draw) and are nested across budgets within a draw
    (50 within 200 within 500); identical across training seeds and methods
  - calibration masks depend only on (dataset, budget, draw, M); identical across training seeds and methods
  - every method in a cell uses the same logits (one frozen model per dataset x seed)
Usage:  python run_grid.py [--local-arff-dir DIR] [--out grid_out] [--quick]
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

import checks as ck
import recalx_core as rc
from run_pilot import env_info

GRID_CFG = {
    "datasets": ["electricity", "credit"],
    "train_seeds": [0, 1, 2],
    "budgets": [50, 200, 500],
    "draws": [0, 1, 2],
    "M_list": [5, 10],            # M=5 primary (App B.3); M=10 secondary (main text p.6)
    "B": 10,
    "data_split_seed": 0,
    "cal_share_of_val": 0.5,
    "nested_seed": 10_000,        # seed base for the nested calibration draws
    "cal_mask_seed": 1000,
    "eval_mask_seed": 2000,
    "eval_copies": 1,
    "batch_size": 256,
    "arff_dir": None,
    "verify_remote_meta": True,
    "check_train_repeat": True,
    "standardize": None,          # REQUIRED decision: True (z-score, train stats) or False (paper text: none)
}


def calibration_ids(y, pool, budgets, draw, seed_base):
    """Nested stratified draws: largest budget first, smaller ones are stratified subsets of it."""
    out, parent = {}, pool
    for n in sorted(budgets, reverse=True):
        parent = rc.draw_calibration_ids(y, parent, n, seed_base + 97 * draw + n)
        out[n] = parent
    return out


def run_grid(cfg, out_dir="grid_out"):
    cfg = {**GRID_CFG, **cfg}
    os.makedirs(out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    B = cfg["B"]
    rows, temps_rows, check_rows, timing_rows, prov = [], [], [], [], {}
    t_all = time.perf_counter()

    for ds in cfg["datasets"]:
        t = time.perf_counter()
        arff = os.path.join(cfg["arff_dir"], f"{ds}.arff") if cfg["arff_dir"] else None
        X, y, classes, feats, prov[ds] = rc.load_openml_dataset(ds, arff, cfg["verify_remote_meta"])
        d, K = X.shape[1], int(y.max()) + 1
        did = rc.DATASETS[ds]["data_id"]  # stable per-dataset seed component
        parts = rc.make_partitions(y, cfg["data_split_seed"], cal_share_of_val=cfg["cal_share_of_val"])
        if cfg["standardize"] is None:
            raise ValueError("cfg['standardize'] must be set explicitly (True/False); see ERROR_LOG #12")
        if cfg["standardize"]:  # project deviation (C): z-score with TRAIN-partition statistics only
            mu, sd = X[parts["train"]].mean(0), X[parts["train"]].std(0)
            sd = np.where(sd > 0, sd, 1.0)
            X = ((X - mu) / sd).astype(np.float32)
            prov[ds]["standardization"] = {"mean": mu.tolist(), "std": sd.tolist()}
        baseline = X[parts["train"]].mean(0)  # training-feature mean (= 0 after standardisation)
        test = parts["test"]
        ev = rc.build_perturbed(test, X, y, baseline, B, cfg["eval_copies"],
                                np.random.default_rng([cfg["eval_mask_seed"], did]))
        cal = {dr: calibration_ids(y, parts["cal_pool"], cfg["budgets"], dr, cfg["nested_seed"]) for dr in cfg["draws"]}
        psets = {(n, dr, M): rc.build_perturbed(cal[dr][n], X, y, baseline, B, M,
                                                np.random.default_rng([cfg["cal_mask_seed"], did, dr, n, M]))
                 for dr in cfg["draws"] for n in cfg["budgets"] for M in cfg["M_list"]}
        prov[ds].update(partition_sizes={k: int(len(v)) for k, v in parts.items()},
                        n_unique_test_cases=int(len(test)), empty_bins=ev["empty_bins"])
        check_rows.append({"dataset": ds, **ck.check_partitions(parts, cal[cfg["draws"][0]][max(cfg["budgets"])])})
        for dr in cfg["draws"]:
            nest = all(np.isin(cal[dr][a], cal[dr][b]).all() for a, b in zip(sorted(cfg["budgets"]), sorted(cfg["budgets"])[1:]))
            check_rows.append({"dataset": ds, "draw": dr, **ck._r("calibration draws nested across budgets", nest)})
        for (n, dr, M), pc in psets.items():
            check_rows.append({"dataset": ds, "budget": n, "draw": dr, "M": M,
                               **ck.check_perturbed_set(pc, X, baseline, cal[dr][n], M, d, B)})
        np.savez_compressed(os.path.join(out_dir, f"{ds}_design.npz"), eval_orig_id=ev["orig_id"], eval_keep=ev["keep"],
                            eval_bin=ev["bin"], eval_n_pert=ev["n_pert"], y=y, d=d,
                            **{f"part_{k}": v for k, v in parts.items()},
                            **{f"cal_d{dr}_n{n}": cal[dr][n] for dr in cfg["draws"] for n in cfg["budgets"]})
        timing_rows.append({"dataset": ds, "stage": "data+design", "seconds": time.perf_counter() - t})

        for seed in cfg["train_seeds"]:
            model, tinfo = rc.train_mlp(X[parts["train"]], y[parts["train"]], X[parts["model_sel"]],
                                        y[parts["model_sel"]], K, seed, device, cfg["batch_size"])
            timing_rows.append({"dataset": ds, "train_seed": seed, "stage": "train", "seconds": tinfo["train_seconds"],
                                "epochs_run": tinfo["epochs_run"], "best_val_loss": tinfo["best_val_loss"]})
            torch.save({"state_dict": model.state_dict(), "d": d, "K": K, "baseline": baseline, "dataset": ds,
                        "train_seed": seed, "train_log": tinfo["log"]}, os.path.join(out_dir, f"{ds}_seed{seed}_model.pt"))
            h0 = rc.param_hash(model)
            t = time.perf_counter()
            ev_logits = rc.compute_logits(model, ev["x"], device)
            clean_logits = rc.compute_logits(model, X[test], device)
            np.savez_compressed(os.path.join(out_dir, f"{ds}_seed{seed}_eval_logits.npz"),
                                eval_logits=ev_logits, clean_test_logits=clean_logits)
            timing_rows.append({"dataset": ds, "train_seed": seed, "stage": "eval_logits",
                                "seconds": time.perf_counter() - t, "queries": int(len(ev["x"]) + len(test))})
            if cfg["check_train_repeat"]:
                t = time.perf_counter()
                m2, _ = rc.train_mlp(X[parts["train"]], y[parts["train"]], X[parts["model_sel"]],
                                     y[parts["model_sel"]], K, seed, device, cfg["batch_size"])
                diff = float(np.abs(rc.compute_logits(m2, X[test], device) - clean_logits).max())
                check_rows.append({"dataset": ds, "train_seed": seed,
                                   **ck._r("training repeatable under fixed seed", diff < 1e-4, f"{diff:.2e}")})
                timing_rows.append({"dataset": ds, "train_seed": seed, "stage": "train_repeat_check",
                                    "seconds": time.perf_counter() - t})

            for (n, dr, M), pc in psets.items():
                key = {"dataset": ds, "train_seed": seed, "budget": n, "draw": dr, "M": M}
                t = time.perf_counter()
                pl = rc.compute_logits(model, pc["x"], device)
                cl = rc.compute_logits(model, X[cal[dr][n]], device)
                cals, fit_s = rc.fit_all_calibrators(cl, y[cal[dr][n]], pl, pc["y"], pc["bin"], B)
                for r in rc.evaluate(cals, ev_logits, ev["y"], ev["bin"], B):
                    rows.append({**key, "split": "test_perturbed", **r})
                for r in rc.evaluate(cals, clean_logits, y[test], np.zeros(len(test), int), B):
                    rows.append({**key, "split": "test_clean", **r})
                for name, c in cals.items():
                    temps_rows.append({**key, "method": name, **{f"T_bin{b}": float(c.temps[b]) for b in range(B)},
                                       "empty_bins": json.dumps(c.info.get("empty_bins", []))})
                timing_rows.append({**key, "stage": "calibrate+eval", "seconds": time.perf_counter() - t,
                                    "fit_seconds": fit_s, "queries": int(len(pl) + len(cl))})
                for c in (ck.check_temperatures(cals), ck.check_probabilities(cals, ev_logits, ev["bin"]),
                          ck.check_argmax_preserved(cals, ev_logits, ev["bin"]),
                          ck.check_one_bin_equals_pooled(pl, pc["y"])):
                    check_rows.append({**key, **c})
            check_rows.append({"dataset": ds, "train_seed": seed,
                               **ck.check_params_unchanged(h0, rc.param_hash(model))})
            print(f"[{ds} seed {seed}] done, {time.perf_counter() - t_all:.1f}s elapsed", flush=True)

    check_rows += [{"dataset": "SYNTHETIC", **c} for c in ck.unit_checks()]
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "results.csv"), index=False)
    pd.DataFrame(temps_rows).to_csv(os.path.join(out_dir, "temps.csv"), index=False)
    pd.DataFrame(check_rows).to_csv(os.path.join(out_dir, "checks.csv"), index=False)
    pd.DataFrame(timing_rows).to_csv(os.path.join(out_dir, "timings.csv"), index=False)
    meta = {"config": cfg, "env": env_info(), "provenance": prov, "device": device,
            "total_seconds": time.perf_counter() - t_all}
    with open(os.path.join(out_dir, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=1, default=str)
    n_fail = int((~pd.DataFrame(check_rows)["passed"].astype(bool)).sum())
    print(f"grid finished in {meta['total_seconds']:.1f}s; {len(check_rows) - n_fail}/{len(check_rows)} checks passed")
    return meta


if __name__ == "__main__":
    args = sys.argv[1:]
    cfg = {}
    if "--local-arff-dir" in args:
        cfg["arff_dir"] = args[args.index("--local-arff-dir") + 1]
    if "--standardize" in args:
        cfg["standardize"] = args[args.index("--standardize") + 1].lower() == "true"
    if "--quick" in args:  # tiny configuration for debugging only
        cfg.update(train_seeds=[0], budgets=[50], draws=[0], M_list=[5], check_train_repeat=False)
    out = args[args.index("--out") + 1] if "--out" in args else "grid_out"
    run_grid(cfg, out)
