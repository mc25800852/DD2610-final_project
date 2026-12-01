"""Remove-and-retrain r2 (paper-only track). Protocol: SPEC_RR_r2.md (frozen 2026-11-29).

Reuses the frozen modules (recalx_core, run_grid, run_pilot, checks, remove_retrain) without modifying them.

  state = plan(cfg, out)   training samples only: Shapley, rankings, diagnostics, deduplicated job list. NO test access.
  execute(state)           r1 determinism gate, retraining (train / model_sel only), then the single final test stage.
"""
import hashlib
import itertools
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

import checks as ck
import recalx_core as rc
import remove_retrain as r1
import run_grid as rg
import run_pilot as rp

CFG = {
    "datasets": ["electricity", "credit"],
    "base_seeds": [0, 1, 2],
    "cal_budget": 200, "cal_draw": 0, "cal_M": 5,
    "retrain_seeds": [0, 123, 456],
    "topk": [1, 2, 3, 4, 5],
    "project_levels": [0.2, 0.4],
    "n_random_sets": 5, "random_seed": 3000,
    "n_explain": 1000, "explain_seed": 4000,
    "perm_seed": 5000, "perm_candidates": {"electricity": [64], "credit": [64, 128, 256]},
    "n_exact_check": 200, "exact_subset_seed": 6000, "tau_min": 0.9, "rule_topk": 5,
    "n_boot": 1000, "boot_seed": 7000,
    "batch_size": 256,
    "import_r1": True, "r1_results": "r1_retrain_results.csv", "r1_tol": 1e-6,
    "time_gate_after": 6, "time_gate_seconds": 3600,
    "frozen_dir": ".",
    "arff_dir": None, "verify_remote_meta": True,
    "synthetic": False,
}
SYNTH_D = {"electricity": 7, "credit": 10}
JOB_CONTEXT = "split=seed0;std=train-z;mlp=3x64,drop0.2,adam1e-3,batch256,ep30,pat5"


def lf_sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()


def base_path(cfg, ds, seed):
    return os.path.join(cfg["frozen_dir"], f"rr2_base_{ds}_s{seed}.npz")


def freeze_all(grid_dir, out_dir="."):
    """Run ONCE locally: packs the six Kaggle grid base models with their ReCalX temperatures (200, draw 0, M 5)."""
    metas = {}
    for ds in CFG["datasets"]:
        for s in CFG["base_seeds"]:
            metas[f"{ds}_s{s}"] = r1.freeze_base(os.path.join(grid_dir, f"{ds}_seed{s}_model.pt"),
                                                 os.path.join(grid_dir, "temps.csv"),
                                                 os.path.join(out_dir, f"rr2_base_{ds}_s{s}.npz"), ds, s,
                                                 CFG["cal_budget"], CFG["cal_draw"], CFG["cal_M"])
    return metas


# ----------------------------------------------------------------------------- data and bases
def load_data(cfg, ds):
    if cfg["synthetic"]:
        X, y = rp.make_synthetic(n=12000, d=SYNTH_D[ds], seed=cfg["datasets"].index(ds))
        feats, did, prov = [f"x{j}" for j in range(X.shape[1])], 1 + cfg["datasets"].index(ds), {"SYNTHETIC": True}
    else:
        arff = os.path.join(cfg["arff_dir"], f"{ds}.arff") if cfg["arff_dir"] else None
        X, y, _, feats, prov = rc.load_openml_dataset(ds, arff, cfg["verify_remote_meta"])
        did = rc.DATASETS[ds]["data_id"]
    parts = rc.make_partitions(y, rg.GRID_CFG["data_split_seed"], cal_share_of_val=rg.GRID_CFG["cal_share_of_val"])
    mu, sd = X[parts["train"]].mean(0), X[parts["train"]].std(0)
    sd = np.where(sd > 0, sd, 1.0)
    X = ((X - mu) / sd).astype(np.float32)
    return dict(ds=ds, X=X, y=y, parts=parts, feats=list(feats), did=did, d=X.shape[1], K=int(y.max()) + 1,
                baseline=X[parts["train"]].mean(0), B=rg.GRID_CFG["B"], prov=prov)


def load_base(cfg, D, seed, device, checks):
    ds, X, y, parts, B = D["ds"], D["X"], D["y"], D["parts"], D["B"]
    tag = {"dataset": ds, "base_seed": seed}
    fit_cfg = {k: cfg[k] for k in ("cal_budget", "cal_draw", "cal_M")}
    if cfg["synthetic"]:
        model, _ = rc.train_mlp(X[parts["train"]], y[parts["train"]], X[parts["model_sel"]], y[parts["model_sel"]],
                                D["K"], seed, device, cfg["batch_size"])
        temps, _ = r1.fit_recalx_grid_recipe(model, X, y, parts, D["baseline"], D["did"], fit_cfg, B, device)
        meta = {"SYNTHETIC": True, "param_hash": rc.param_hash(model)}
    else:
        model, temps, base_frozen, meta = r1.load_frozen(base_path(cfg, ds, seed))
        model = model.to(device)
        checks.append({**tag, **ck._r("frozen model param hash matches", rc.param_hash(model) == meta["param_hash"])})
        checks.append({**tag, **ck._r("frozen config matches cfg",
                                      meta["dataset"] == ds and meta["base_train_seed"] == seed
                                      and all(meta[k] == cfg[k] for k in ("cal_budget", "cal_draw", "cal_M")))})
        diff = float(np.abs(base_frozen - D["baseline"]).max())
        checks.append({**tag, **ck._r("recomputed baseline = frozen baseline", diff < 1e-5, f"{diff:.2e}")})
        refit, _ = r1.fit_recalx_grid_recipe(model, X, y, parts, D["baseline"], D["did"], fit_cfg, B, device)
        rel = float((np.abs(refit - temps) / temps)[:B - 1].max())
        checks.append({**tag, **ck._r("ReCalX refit reproduces frozen T (bins 0..B-2, rel < 1e-4)", rel < 1e-4,
                                      f"{rel:.2e}; last bin refit {refit[-1]:.4g} frozen {temps[-1]:.4g}")})
    checks.append({**tag, **ck._r("temperatures finite and positive", np.all(np.isfinite(temps)) and np.all(temps > 0))})
    return model, np.asarray(temps, np.float64), meta


# ----------------------------------------------------------------------------- explanations
def explain(cfg, D, model, temps, n_perms, expl_ids, sub, device):
    """One sampled-Shapley run on the 1000 training samples (both predictors, shared permutations)
    plus exact Shapley on the preselected subset."""
    Xe = D["X"][expl_ids]
    preds = {"uncalibrated": np.ones(D["B"]), "recalx": temps}
    z = rc.compute_logits(model, Xe, device)
    target = z.argmax(1)
    target.flags.writeable = False
    th = hashlib.sha256(target.tobytes()).hexdigest()
    t0 = time.perf_counter()
    sh, info = r1.sampled_shapley(model, Xe, D["baseline"], preds, target, n_perms,
                                  np.random.default_rng([cfg["perm_seed"], D["did"]]), D["B"], device)
    t_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    ex = r1.exact_shapley(model, Xe[sub], D["baseline"], preds, target[sub], D["B"], device)
    t_e = time.perf_counter() - t0
    d, B = D["d"], D["B"]
    pf = info.pop("logits")
    T_step = temps[rc.bin_of_count(d - np.arange(d + 1), d, B)]
    chk = [
        ck._r("argmax unchanged by ReCalX at every sampled coalition",
              np.array_equal(pf.argmax(-1), (pf / T_step[None, None, :, None]).argmax(-1))),
        ck._r("A1 target = clean uncalibrated argmax = clean ReCalX argmax",
              np.array_equal(target, rc.softmax_T(z, np.full(len(z), temps[0])).argmax(1))),
        ck._r("A1 target unchanged after explanation runs", hashlib.sha256(target.tobytes()).hexdigest() == th, th[:16]),
        {"check": "DIAG share of coalitions whose argmax differs from the fixed target", "passed": True,
         "detail": f"{float((pf.argmax(-1) != target[:, None, None]).mean()):.4f}"},
    ]
    for name in preds:
        eff = np.abs(sh[name]["phi"].sum(1) - (sh[name]["v_full"] - sh[name]["v_empty"])).max()
        # v_full / v_empty come from the first permutation; identical inputs differ by float32 batch-position noise
        # (logits up to ~5e-7), so the tolerance is 1e-6 (ERROR_LOG #37). Per permutation the identity is exact.
        chk.append(ck._r(f"Shapley efficiency ({name}, tol 1e-6)", float(eff) < 1e-6, f"{eff:.1e}"))
    return {"sh": {n: sh[n]["phi"] for n in preds}, "ex": ex, "target": target, "checks": chk,
            "perm_sha256": info["perm_sha256"], "n_queries": info["n_queries"], "t_sampled": t_s, "t_exact": t_e}


def estimator_rows(cfg, D, seed, E, sub, P):
    rows = []
    for name in ("uncalibrated", "recalx"):
        ps, pe = E["sh"][name][sub], E["ex"][name]
        err = ps - pe
        rs = r1.ranking_from_importance(r1.global_importance(ps)[0])
        rx = r1.ranking_from_importance(r1.global_importance(pe)[0])
        rfull = r1.ranking_from_importance(r1.global_importance(E["sh"][name])[0])
        row = {"dataset": D["ds"], "base_seed": seed, "predictor": name, "n_perms": P, "n_subset": len(sub),
               "max_abs_err": float(np.abs(err).max()), "mean_abs_err": float(np.abs(err).mean()),
               "rmse": float(np.sqrt((err ** 2).mean())),
               "rel_mean_abs_err": float(np.abs(err).mean() / np.abs(pe).mean()),
               "per_sample_rank_match_frac": float(np.mean(
                   [np.array_equal(r1.ranking_from_importance(np.abs(a)), r1.ranking_from_importance(np.abs(b)))
                    for a, b in zip(ps, pe)])),
               "tau_sampled_vs_exact_subset": r1.kendall_tau(rs, rx),
               "tau_primary1000_vs_exact_subset": r1.kendall_tau(rfull, rx)}
        for k in cfg["topk"]:
            row[f"top{k}_sampled_eq_exact_subset"] = set(rs[:k]) == set(rx[:k])
            row[f"top{k}_primary_eq_exact_subset"] = set(rfull[:k]) == set(rx[:k])
        rows.append(row)
    return rows


def rule_pass(cfg, rows):
    k = cfg["rule_topk"]
    return all(r["tau_sampled_vs_exact_subset"] >= cfg["tau_min"] and r[f"top{k}_sampled_eq_exact_subset"] for r in rows)


# ----------------------------------------------------------------------------- bootstrap (no retraining)
def bootstrap(cfg, D, seed, phis):
    n, d = next(iter(phis.values())).shape
    rng = np.random.default_rng([cfg["boot_seed"], D["did"], seed])
    idx = rng.integers(0, n, (cfg["n_boot"], n))               # same resamples for both predictors
    W = np.stack([np.bincount(i, minlength=n) for i in idx]).astype(np.float64)
    topk_rows, pos_rows, boot_rank = [], [], {}
    for name, phi in phis.items():
        g0 = np.abs(phi).mean(0)
        r0 = r1.ranking_from_importance(g0)
        G = W @ np.abs(phi) / n                                  # (n_boot, d)
        R = np.argsort(-G, axis=1, kind="stable")                # ties -> lower feature index, as A6
        boot_rank[name] = R
        for k in cfg["topk"]:
            sets = [frozenset(r[:k].tolist()) for r in R]
            prim = frozenset(r0[:k].tolist())
            gap = G[:, r0[k - 1]] - G[:, r0[k]]
            topk_rows.append({"dataset": D["ds"], "base_seed": seed, "predictor": name, "k": k,
                              "p_topk_set_equals_primary": float(np.mean([s == prim for s in sets])),
                              "gap_rank_k_minus_k1": float(g0[r0[k - 1]] - g0[r0[k]]),
                              "gap_boot_p2.5": float(np.quantile(gap, 0.025)),
                              "gap_boot_p97.5": float(np.quantile(gap, 0.975))})
        for j in range(d):
            pos = np.argmax(R == j, axis=1)
            pos_rows.append({"dataset": D["ds"], "base_seed": seed, "predictor": name, "feature": D["feats"][j],
                             **{f"p_rank{q + 1}": float(np.mean(pos == q)) for q in range(d)}})
    for k in cfg["topk"]:
        a, b = boot_rank["uncalibrated"][:, :k], boot_rank["recalx"][:, :k]
        pdiff = float(np.mean([set(x) != set(y) for x, y in zip(a.tolist(), b.tolist())]))
        for r in topk_rows:
            if r["k"] == k and r["dataset"] == D["ds"] and r["base_seed"] == seed:
                r["p_predictor_sets_differ"] = pdiff
    return topk_rows, pos_rows, boot_rank


# ----------------------------------------------------------------------------- stage A: plan
def plan(cfg=None, out_dir="rr2_out"):
    cfg = {**CFG, **(cfg or {})}
    os.makedirs(out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t_all = time.perf_counter()
    checks, timings, est, rule, rank_rows, boot_top, boot_pos, sets, extra = [], [], [], [], [], [], [], [], []
    data, bases = {}, {}
    for ds in cfg["datasets"]:
        t = time.perf_counter()
        D = load_data(cfg, ds)
        data[ds] = D
        d, parts, feats = D["d"], D["parts"], D["feats"]
        timings.append({"stage": "data", "dataset": ds, "seconds": time.perf_counter() - t})
        er = np.random.default_rng([cfg["explain_seed"], D["did"]])
        expl_ids = np.sort(er.choice(parts["train"], size=min(cfg["n_explain"], len(parts["train"])), replace=False))
        xr = np.random.default_rng([cfg["exact_subset_seed"], D["did"]])
        sub = np.sort(xr.choice(len(expl_ids), size=min(cfg["n_exact_check"], len(expl_ids)), replace=False))
        checks.append({"dataset": ds, **ck._r("explanation samples are training samples only",
                                              np.isin(expl_ids, parts["train"]).all())})
        loaded = {s: load_base(cfg, D, s, device, checks) for s in cfg["base_seeds"]}
        bases[ds] = {s: v[2] for s, v in loaded.items()}

        # Shapley budget: smallest candidate that passes the pre-declared rule for all base models x predictors
        cands = cfg["perm_candidates"][ds]
        for P in cands:
            runs, rows_P = {}, []
            for s in cfg["base_seeds"]:
                model, temps, _ = loaded[s]
                runs[s] = explain(cfg, D, model, temps, P, expl_ids, sub, device)
                rows_P += estimator_rows(cfg, D, s, runs[s], sub, P)
                timings.append({"stage": "explanation_sampled", "dataset": ds, "base_seed": s, "n_perms": P,
                                "seconds": runs[s]["t_sampled"], "queries": runs[s]["n_queries"]})
                timings.append({"stage": "explanation_exact_subset", "dataset": ds, "base_seed": s, "n_perms": P,
                                "seconds": runs[s]["t_exact"]})
            ok = rule_pass(cfg, rows_P)
            adaptive = len(cands) > 1
            rule.append({"dataset": ds, "n_perms": P, "adaptive_rule_applies": adaptive, "passes_rule": ok,
                         "min_tau": min(r["tau_sampled_vs_exact_subset"] for r in rows_P),
                         "top5_all_equal": all(r[f"top{cfg['rule_topk']}_sampled_eq_exact_subset"] for r in rows_P)})
            if ok or not adaptive:
                break
        chosen = P
        if adaptive and not ok:
            print(f"[plan] {ds}: NO candidate passed the rule; using P = {chosen} and reporting the failure")
        est += rows_P

        npz = {"expl_ids": expl_ids, "exact_subset_rows": sub}
        for s in cfg["base_seeds"]:
            E = runs[s]
            checks += [{"dataset": ds, "base_seed": s, **c} for c in E["checks"]]
            imp = {}
            for name, phi in E["sh"].items():
                g_abs, g_signed = r1.global_importance(phi)
                r = r1.ranking_from_importance(g_abs)
                imp[name] = r
                npz[f"phi_{name}_s{s}"] = phi
                npz[f"phi_exact_subset_{name}_s{s}"] = E["ex"][name]
                for j in range(d):
                    rank_rows.append({"dataset": ds, "base_seed": s, "predictor": name, "n_perms": chosen,
                                      "feature": feats[j], "feature_idx": j, "mean_abs_phi": g_abs[j],
                                      "mean_signed_phi_DIAG": g_signed[j], "rank": int(np.where(r == j)[0][0]) + 1})
                for k in cfg["topk"]:
                    sets.append({"dataset": ds, "base_seed": s, "condition": f"top_{name}", "k": k, "rep": 0,
                                 "removed": tuple(sorted(int(j) for j in r[:k]))})
                prefix = [set(r[:k].tolist()) for k in cfg["topk"]]
                checks.append({"dataset": ds, "base_seed": s, **ck._r(
                    f"nested removal sets ({name})", all(a < b for a, b in zip(prefix, prefix[1:])))})
            npz[f"target_s{s}"] = E["target"]
            bt, bp, boot_rank = bootstrap(cfg, D, s, E["sh"])
            boot_top += bt
            boot_pos += bp
            extra.append((ds, s, boot_rank))
        np.savez_compressed(os.path.join(out_dir, f"local_attributions_{ds}.npz"), **npz)

        sets.append({"dataset": ds, "base_seed": -1, "condition": "no_removal", "k": 0, "rep": 0, "removed": ()})
        for k in cfg["topk"]:
            combos = list(itertools.combinations(range(d), k))
            rr = np.random.default_rng([cfg["random_seed"], D["did"], k])
            pick = rr.choice(len(combos), size=min(cfg["n_random_sets"], len(combos)), replace=False)
            for i, c in enumerate(pick):
                sets.append({"dataset": ds, "base_seed": -1, "condition": "random", "k": k, "rep": i,
                             "removed": tuple(combos[c])})

    for s in sets:
        D = data[s["dataset"]]
        d = D["d"]
        s["retained"] = tuple(j for j in range(d) if j not in s["removed"])
        s["removed_of_d"] = f"{s['k']}/{d}"
        s["removed_names"] = "|".join(D["feats"][j] for j in s["removed"])
        s["project_level"] = next((f"{int(100 * f)}%" for f in cfg["project_levels"] if r1.n_remove(f, d) == s["k"]), "")
    checks.append(ck._r("removal sizes correct", all(len(s["removed"]) == s["k"] and
                                                     len(s["retained"]) == data[s["dataset"]]["d"] - s["k"] for s in sets)))

    # ---- deduplicated job list; r1 cache
    cache = {}
    if cfg["import_r1"]:
        r1res = pd.read_csv(cfg["r1_results"], dtype={"removed": str})
        d_el = data["electricity"]["d"]
        for _, row in r1res.iterrows():
            removed = set() if pd.isna(row["removed"]) else {int(v) for v in str(row["removed"]).split("|")}
            key = ("electricity", tuple(j for j in range(d_el) if j not in removed), int(row["retrain_seed"]))
            vals = {c: row[c] for c in ("test_ce", "test_acc", "epochs_run", "best_model_sel_ce", "train_seconds")}
            if key in cache:
                assert abs(cache[key]["test_ce"] - vals["test_ce"]) < 1e-12, "inconsistent duplicate rows in r1 results"
            cache[key] = vals
    jobs = {}
    for s in sets:
        for seed in cfg["retrain_seeds"]:
            key = (s["dataset"], s["retained"], seed)
            if key not in jobs:
                jobs[key] = {"dataset": key[0], "retained": "|".join(map(str, key[1])), "retrain_seed": seed,
                             "n_features": len(key[1]), "source": "r1" if key in cache else "r2", "context": JOB_CONTEXT,
                             "n_conditions_using": 0}
            jobs[key]["n_conditions_using"] += 1
    plan_df = pd.DataFrame(jobs.values())
    checks.append(ck._r("no duplicate job keys", not plan_df.duplicated(["dataset", "retained", "retrain_seed"]).any()))

    extra_rows = []
    for ds, s, boot_rank in extra:
        have = {frozenset(x["removed"]) for x in sets if x["dataset"] == ds}
        for name, R in boot_rank.items():
            for k in cfg["topk"]:
                freq = pd.Series([frozenset(r[:k].tolist()) for r in R]).value_counts(normalize=True)
                extra_rows += [{"dataset": ds, "base_seed": s, "predictor": name, "k": k,
                                "removed": "|".join(map(str, sorted(fs))), "boot_freq": float(v)}
                               for fs, v in freq.items() if v >= 0.05 and fs not in have]

    sel = pd.DataFrame([{**s, "removed": "|".join(map(str, s["removed"])),
                         "retained": "|".join(map(str, s["retained"]))} for s in sets])
    W = lambda df, f: pd.DataFrame(df).to_csv(os.path.join(out_dir, f), index=False)
    for df, f in ((est, "estimator_check.csv"), (rule, "p_rule.csv"), (rank_rows, "global_importance.csv"),
                  (boot_top, "bootstrap_topk.csv"), (boot_pos, "bootstrap_rank_positions.csv"),
                  (extra_rows, "bootstrap_uncovered_sets.csv"), (sel, "selected_sets.csv"), (plan_df, "plan.csv"),
                  (checks, "checks_plan.csv")):
        W(df, f)
    timings.append({"stage": "plan_total", "seconds": time.perf_counter() - t_all})
    n_fail = sum(not bool(c["passed"]) for c in checks)
    print(f"[plan] checks failed: {n_fail} / {len(checks)}")
    print(pd.DataFrame(rule).to_string(index=False))
    summary = plan_df.groupby(["dataset", "source"]).size().unstack(fill_value=0)
    print("[plan] unique retraining jobs by dataset and source (r1 = imported, r2 = to train):")
    print(summary.to_string())
    print(f"[plan] jobs to train now: {int((plan_df.source == 'r2').sum())}"
          + (" + 3 determinism-check jobs" if cfg["import_r1"] else ""))
    return dict(cfg=cfg, out=out_dir, device=device, data=data, bases=bases, sets=sets, jobs=jobs, cache=cache,
                checks=checks, timings=timings, boot_top=boot_top, t_all=t_all, n_plan_fail=n_fail)


# ----------------------------------------------------------------------------- stage B: retrain, then test
def _train(S, key):
    ds, retained, seed = key
    D, cols = S["data"][ds], list(retained)
    X, y, parts = D["X"], D["y"], D["parts"]
    m, info = rc.train_mlp(X[parts["train"]][:, cols], y[parts["train"]], X[parts["model_sel"]][:, cols],
                           y[parts["model_sel"]], D["K"], seed, S["device"], S["cfg"]["batch_size"])
    assert m.net[0].in_features == len(cols)
    return m, info


def _test(S, key, model):
    ds, retained, _ = key
    D = S["data"][ds]
    te = D["parts"]["test"]
    p = rc.softmax_T(rc.compute_logits(model, D["X"][te][:, list(retained)], S["device"]), np.ones(len(te)))
    return rc.nll(p, D["y"][te]), float((p.argmax(1) == D["y"][te]).mean())


def execute(S):
    cfg, out, jobs, cache, checks, timings = (S[k] for k in ("cfg", "out", "jobs", "cache", "checks", "timings"))
    if S["n_plan_fail"]:
        raise RuntimeError("blocking checks failed in the plan stage; see checks_plan.csv. Nothing was retrained.")
    tol = cfg["r1_tol"]

    # ---- determinism gate (model-selection quantities only; no test access here)
    gate = {}
    if cfg["import_r1"]:
        d_el = S["data"]["electricity"]["d"]
        for seed in cfg["retrain_seeds"]:
            key = ("electricity", tuple(range(d_el)), seed)
            m, info = _train(S, key)
            gate[key] = (m, info)
            ref = cache[key]
            same = info["epochs_run"] == int(ref["epochs_run"]) and abs(info["best_val_loss"] - ref["best_model_sel_ce"]) < tol
            checks.append(ck._r(f"r1 determinism: no-removal seed {seed} (epochs, model-selection CE)", same,
                                f"{info['epochs_run']} vs {int(ref['epochs_run'])}; "
                                f"{abs(info['best_val_loss'] - ref['best_model_sel_ce']):.1e}"))
            if not same:
                pd.DataFrame(checks).to_csv(os.path.join(out, "checks.csv"), index=False)
                raise RuntimeError("r1 determinism check failed. Fallback (record it in the error log): rerun plan "
                                   "with import_r1=False.")

    # ---- retraining
    todo = [k for k, j in jobs.items() if j["source"] == "r2"]
    models, t4, credit_t = {}, time.perf_counter(), []
    for i, key in enumerate(todo):
        m, info = _train(S, key)
        models[key] = (m, info)
        if key[0] == "credit":
            credit_t.append(info["train_seconds"])
            if len(credit_t) == cfg["time_gate_after"]:
                left = sum(k[0] == "credit" for k in todo) - len(credit_t)
                proj = float(np.mean(credit_t)) * left
                print(f"[gate] first {len(credit_t)} Credit jobs: {np.mean(credit_t):.2f} s each; "
                      f"projected remaining {proj / 60:.1f} min", flush=True)
                if proj > cfg["time_gate_seconds"]:
                    raise RuntimeError("Credit time gate exceeded; stop and report before continuing.")
        if (i + 1) % 25 == 0:
            print(f"[retrain] {i + 1}/{len(todo)} ({(time.perf_counter() - t4) / 60:.1f} min)", flush=True)
    timings.append({"stage": "retraining", "seconds": time.perf_counter() - t4, "unique_trainings": len(todo)})
    if todo:
        m2, _ = _train(S, todo[0])
        checks.append(ck._r("retraining repeatable under fixed seed",
                            rc.param_hash(m2) == rc.param_hash(models[todo[0]][0])))

    # ---- final stage: test evaluation
    t = time.perf_counter()
    results = {}
    for key, job in jobs.items():
        if job["source"] == "r2":
            m, info = models[key]
            ce, acc = _test(S, key, m)
            v = {"test_ce": ce, "test_acc": acc, "epochs_run": info["epochs_run"],
                 "best_model_sel_ce": info["best_val_loss"], "train_seconds": info["train_seconds"]}
        else:
            v = cache[key]
        d = S["data"][key[0]]["d"]
        removed = [j for j in range(d) if j not in key[1]]
        results[key] = {**job, "removed": "|".join(map(str, removed)),
                        "removed_names": "|".join(S["data"][key[0]]["feats"][j] for j in removed), **v}
    for key, (m, _) in gate.items():
        ce, _acc = _test(S, key, m)
        checks.append(ck._r(f"r1 determinism: no-removal seed {key[2]} test CE", abs(ce - cache[key]["test_ce"]) < tol,
                            f"{abs(ce - cache[key]['test_ce']):.1e}"))
    timings.append({"stage": "test_eval (final)", "seconds": time.perf_counter() - t})
    pd.DataFrame(results.values()).to_csv(os.path.join(out, "retrain_results.csv"), index=False)
    pd.DataFrame(checks).to_csv(os.path.join(out, "checks.csv"), index=False)
    if any(not bool(c["passed"]) for c in checks):
        raise RuntimeError("a blocking check failed; see checks.csv. Summaries were not written.")

    tables = summarise(S, results)
    for name, df in tables.items():
        df.to_csv(os.path.join(out, f"{name}.csv"), index=False)
    timings.append({"stage": "total", "seconds": time.perf_counter() - S["t_all"]})
    pd.DataFrame(timings).to_csv(os.path.join(out, "timings.csv"), index=False)
    here = os.path.dirname(os.path.abspath(__file__))
    code = {f: lf_sha256(os.path.join(here, f)) for f in
            ("recalx_core.py", "checks.py", "run_pilot.py", "run_grid.py", "remove_retrain.py", "remove_retrain2.py")}
    meta = {"config": cfg, "env": rp.env_info(), "code_sha256_lf": code, "frozen_bases": S["bases"],
            "provenance": {ds: D["prov"] for ds, D in S["data"].items()},
            "n_jobs": len(jobs), "n_imported_r1": sum(j["source"] == "r1" for j in jobs.values()),
            "n_checks_failed": 0}
    json.dump(meta, open(os.path.join(out, "run_meta.json"), "w"), indent=1, default=str)
    print(f"[done] checks failed: 0 / {len(checks)}; total {(time.perf_counter() - S['t_all']) / 60:.1f} min")
    return tables


def summarise(S, results):
    """SPEC §7: per base seed, every k; no p-values."""
    cfg = S["cfg"]
    cond = []
    for s in S["sets"]:
        bases = cfg["base_seeds"] if s["base_seed"] == -1 else [s["base_seed"]]
        for b in bases:                                            # shared references are attached to every base seed
            for seed in cfg["retrain_seeds"]:
                r = results[(s["dataset"], s["retained"], seed)]
                cond.append({"dataset": s["dataset"], "base_seed": b, "condition": s["condition"], "k": s["k"],
                             "removed_of_d": s["removed_of_d"], "project_level": s["project_level"], "rep": s["rep"],
                             "removed": "|".join(map(str, s["removed"])), "removed_names": s["removed_names"],
                             "retrain_seed": seed, "test_ce": r["test_ce"], "source": r["source"]})
    cond = pd.DataFrame(cond)
    none = cond[cond.condition == "no_removal"].set_index(["dataset", "base_seed", "retrain_seed"])["test_ce"]
    delta = cond[cond.condition != "no_removal"].join(none.rename("ce_no_removal"),
                                                      on=["dataset", "base_seed", "retrain_seed"])
    delta["delta_ce"] = delta.test_ce - delta.ce_no_removal
    delta["rel_pct"] = 100 * delta.delta_ce / delta.ce_no_removal
    per_set = delta.groupby(["dataset", "base_seed", "condition", "k", "rep", "removed_names"])[
        ["delta_ce", "rel_pct"]].mean().reset_index()
    dvn = per_set.groupby(["dataset", "base_seed", "condition", "k"]).agg(
        mean_delta_ce=("delta_ce", "mean"), min_set=("delta_ce", "min"), max_set=("delta_ce", "max"),
        mean_rel_pct=("rel_pct", "mean")).reset_index()

    prim = []
    for ds in cfg["datasets"]:
        for b in cfg["base_seeds"]:
            for k in cfg["topk"]:
                g = cond[(cond.dataset == ds) & (cond.base_seed == b) & (cond.k == k)]
                u = g[g.condition == "top_uncalibrated"].set_index("retrain_seed")
                x = g[g.condition == "top_recalx"].set_index("retrain_seed")
                D_ = (x.test_ce - u.test_ce).reindex(cfg["retrain_seeds"])
                prim.append({"dataset": ds, "base_seed": b, "k": k, "project_level": u.project_level.iloc[0],
                             "removed_uncalibrated": u.removed_names.iloc[0], "removed_recalx": x.removed_names.iloc[0],
                             "identical_sets": u.removed.iloc[0] == x.removed.iloc[0], "D_mean": D_.mean(),
                             "D_sd_retrain": D_.std(ddof=1), "n_seeds_positive": int((D_ > 0).sum()),
                             **{f"D_seed{s}": D_.loc[s] for s in cfg["retrain_seeds"]}})
    prim = pd.DataFrame(prim)
    across = []
    for (ds, k), g in prim.groupby(["dataset", "k"]):
        across.append({"dataset": ds, "k": k, "n_base": len(g), "n_identical": int(g.identical_sets.sum()),
                       **{f"D_base{b}": float(g[g.base_seed == b].D_mean.iloc[0]) for b in cfg["base_seeds"]},
                       "D_mean": g.D_mean.mean(), "D_min": g.D_mean.min(), "D_max": g.D_mean.max(),
                       "n_base_recalx_higher": int((g.D_mean > 0).sum()), "n_base_recalx_lower": int((g.D_mean < 0).sum())})
    across = pd.DataFrame(across)

    boot = pd.DataFrame(S["boot_top"])
    var = []
    for (ds, k), g in cond[cond.condition.str.startswith("top_")].groupby(["dataset", "k"]):
        sd_re = g.drop_duplicates(["removed", "retrain_seed"]).groupby("removed").test_ce.std(ddof=1)
        by_base = g.groupby(["condition", "base_seed"]).test_ce.mean().unstack("condition")
        bk = boot[(boot.dataset == ds) & (boot.k == k)]
        var.append({"dataset": ds, "k": k, "mean_sd_over_retrain_seeds_given_set": sd_re.mean(),
                    "range_over_base_seeds_top_uncalibrated": np.ptp(by_base.top_uncalibrated.to_numpy()),
                    "range_over_base_seeds_top_recalx": np.ptp(by_base.top_recalx.to_numpy()),
                    "mean_boot_p_set_stable": bk.p_topk_set_equals_primary.mean(),
                    "calibration_draw_variation": "not measured (one draw)"})
    return {"condition_results": cond, "delta_vs_none": dvn, "primary_contrast": prim, "across_bases": across,
            "variance_description": pd.DataFrame(var)}


if __name__ == "__main__":
    args = sys.argv[1:]
    cfg = {}
    if "--synthetic" in args:
        cfg.update(synthetic=True, import_r1=False, n_explain=200, n_exact_check=50, n_boot=100,
                   perm_candidates={"electricity": [8], "credit": [8, 16]})
    if "--import-from" in args:
        cfg.update(import_r1=True, r1_results=args[args.index("--import-from") + 1])
    out = args[args.index("--out") + 1] if "--out" in args else "rr2_out"
    execute(plan(cfg, out))
