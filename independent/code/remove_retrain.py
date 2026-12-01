"""Remove-and-retrain (ROAR-style) pilot for the paper-only ReCalX track. Extension r0; spec: SPEC_RR_v0.md.

Reuses the frozen r3 modules (recalx_core, run_grid, run_pilot, checks) without modifying them.
Labels as in the spec: [P] paper-explicit, [Q] our proposal's choice, [A] assumption.

Stages (the test partition is touched ONLY in stage 5):
  1. data + frozen base classifier + frozen ReCalX temperatures (verified against the grid recipe)
  2. sampled Shapley on 1000 TRAINING samples, same coalitions for both predictors -> global rankings
  3. removal sets: top-k (uncalibrated, ReCalX), matched-size random, no-removal
  4. retraining from scratch on the retained columns (train / model_sel only)
  5. test cross-entropy of every retrained model, then paired differences
"""
import hashlib
import itertools
import json
import os
import sys
import time
from fractions import Fraction

import numpy as np
import pandas as pd
import torch

import checks as ck
import recalx_core as rc
import run_grid as rg
import run_pilot as rp

RR_CFG = {
    "dataset": "electricity",
    "arff_dir": None,
    "verify_remote_meta": True,
    "synthetic": False,
    "frozen_base": "rr_frozen_electricity_seed0.npz",
    # frozen base / calibration configuration [Q]
    "base_train_seed": 0,
    "cal_budget": 200, "cal_draw": 0, "cal_M": 5,
    # explanations
    "n_explain": 1000,            # [P] 1000 training samples
    "explain_seed": 4000,
    "n_perms": 64,                # [A] permutation-sampling budget per sample
    "perm_seed": 5000,            # primary Monte Carlo stream (shared by both predictors)
    "perm_seed_repeat": 5001,     # independent stream, ranking-stability diagnostic only
    "n_exact_check": 200,         # preselected training-sample subset: exact vs sampled Shapley (diagnostic)
    "exact_subset_seed": 6000,
    # removal
    "removal_fracs": [0.2, 0.4],  # [Q]
    "n_random_sets": 5,           # [A] matched-size random subsets per k
    "random_seed": 3000,
    # retraining
    "retrain_seeds": [0, 123, 456],  # [P] seeds named in App B.4
    "batch_size": 256,            # max_epochs 30 / patience 5 / Adam 1e-3 are train_mlp defaults [P]
    "check_retrain_repeat": True,
}


# ----------------------------------------------------------------------------- utilities
def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def code_hashes():
    here = os.path.dirname(os.path.abspath(__file__))
    out = {}
    for f in ("recalx_core.py", "checks.py", "run_pilot.py", "run_grid.py", "remove_retrain.py"):
        p = os.path.join(here, f)
        out[f] = file_sha256(p) if os.path.exists(p) else None
    return out


def n_remove(frac, d):
    """[Q] k = round-half-up(frac * d) in exact rational arithmetic, clipped to [1, d-1]."""
    q = Fraction(str(frac)) * d
    k = int(q + Fraction(1, 2)) if q >= 0 else 0  # floor(q + 1/2)
    return max(1, min(d - 1, k))


def ranking_from_importance(g):
    """Descending importance; exact ties broken by lower feature index [A]."""
    g = np.asarray(g)
    return np.lexsort((np.arange(len(g)), -g))


# ----------------------------------------------------------------------------- frozen base
def freeze_base(model_pt, temps_csv, out_path, dataset="electricity", seed=0, budget=200, draw=0, M=5):
    """Run ONCE locally: packs the Kaggle-trained base model and its ReCalX temperatures into one npz."""
    c = torch.load(model_pt, map_location="cpu", weights_only=False)
    t = pd.read_csv(temps_csv)
    row = t[(t.dataset == dataset) & (t.train_seed == seed) & (t.budget == budget) & (t.draw == draw)
            & (t.M == M) & (t.method == "recalx")]
    assert len(row) == 1, row
    B = sum(col.startswith("T_bin") for col in t.columns)
    temps = row[[f"T_bin{b}" for b in range(B)]].to_numpy(np.float64)[0]
    m = rc.MLP(c["d"], c["K"])
    m.load_state_dict(c["state_dict"])
    arrays = {f"sd::{k}": v.cpu().numpy() for k, v in c["state_dict"].items()}
    meta = dict(dataset=dataset, base_train_seed=seed, cal_budget=budget, cal_draw=draw, cal_M=M, B=B,
                d=int(c["d"]), K=int(c["K"]), source_model_sha256=file_sha256(model_pt),
                source_temps_sha256=file_sha256(temps_csv), param_hash=rc.param_hash(m),
                empty_bins=row["empty_bins"].iloc[0])
    np.savez(out_path, recalx_temps=temps, baseline=np.asarray(c["baseline"], np.float32),
             meta=json.dumps(meta), **arrays)
    return meta


def load_frozen(path):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    sd = {k[4:]: torch.as_tensor(z[k]) for k in z.files if k.startswith("sd::")}
    m = rc.MLP(meta["d"], meta["K"])
    m.load_state_dict(sd)
    m.eval()
    return m, z["recalx_temps"].astype(np.float64), z["baseline"].astype(np.float32), meta


def fit_recalx_grid_recipe(model, X, y, parts, baseline, did, cfg, B, device):
    """Re-fits ReCalX exactly as run_grid does for (budget, draw, M): nested draws, same RNG seeds."""
    g = rg.GRID_CFG
    cal = rg.calibration_ids(y, parts["cal_pool"], g["budgets"], cfg["cal_draw"], g["nested_seed"])[cfg["cal_budget"]]
    pc = rc.build_perturbed(cal, X, y, baseline, B, cfg["cal_M"],
                            np.random.default_rng([g["cal_mask_seed"], did, cfg["cal_draw"], cfg["cal_budget"], cfg["cal_M"]]))
    pl = rc.compute_logits(model, pc["x"], device)
    cl = rc.compute_logits(model, X[cal], device)
    cals, _ = rc.fit_all_calibrators(cl, y[cal], pl, pc["y"], pc["bin"], B)
    return cals["recalx"].temps, cal


# ----------------------------------------------------------------------------- Shapley
def _value(logits, temps, n_pert, d, B, target):
    """v(S) = calibrated probability of the explained class; temperature from the perturbed count."""
    bins = rc.bin_of_count(n_pert, d, B)
    p = rc.softmax_T(logits.reshape(-1, logits.shape[-1]), temps[np.asarray(bins).reshape(-1)])
    p = p.reshape(logits.shape)
    return np.take_along_axis(p, target[..., None], axis=-1)[..., 0]


def sampled_shapley(model, Xe, baseline, temps_by_pred, target, n_perms, rng, B, device):
    """Permutation-sampling Shapley values. ONE set of permutations and ONE set of model queries is shared
    by every predictor in temps_by_pred (common random numbers); predictors differ only in the temperature."""
    n, d = Xe.shape
    perms = rng.permuted(np.tile(np.arange(d), (n, n_perms, 1)), axis=2)       # (n, P, d)
    pos = np.argsort(perms, axis=2)                                            # position of feature j
    t = np.arange(d + 1)
    keep = pos[:, :, None, :] < t[None, None, :, None]                         # (n, P, d+1, d): first t kept
    xp = np.where(keep, Xe[:, None, None, :], baseline[None, None, None, :]).astype(np.float32)
    logits = rc.compute_logits(model, xp.reshape(-1, d), device).reshape(n, n_perms, d + 1, -1)
    n_pert = np.broadcast_to(d - t, (n, n_perms, d + 1))
    tgt = np.broadcast_to(target[:, None, None], (n, n_perms, d + 1))
    out = {}
    for name, temps in temps_by_pred.items():
        v = _value(logits, temps, n_pert, d, B, tgt)                           # (n, P, d+1)
        marg = np.diff(v, axis=2)                                              # step s adds perms[:, :, s]
        phi = np.zeros((n, d))
        np.add.at(phi, (np.arange(n)[:, None, None], perms), marg)
        out[name] = {"phi": phi / n_perms, "v_full": v[:, 0, d], "v_empty": v[:, 0, 0]}
    perm_hash = hashlib.sha256(perms.astype(np.int16).tobytes()).hexdigest()
    return out, {"n_queries": int(n * n_perms * (d + 1)), "perm_sha256": perm_hash, "logits": logits}


def exact_shapley(model, Xe, baseline, temps_by_pred, target, B, device):
    n, d = Xe.shape
    subsets = np.array(list(itertools.product([False, True], repeat=d)))       # (2^d, d) keep masks
    xp = np.where(subsets[None], Xe[:, None, :], baseline[None, None, :]).astype(np.float32)
    logits = rc.compute_logits(model, xp.reshape(-1, d), device).reshape(n, len(subsets), -1)
    size = subsets.sum(1)
    idx = {tuple(s): i for i, s in enumerate(subsets)}
    from math import factorial
    w = np.array([factorial(s) * factorial(d - s - 1) / factorial(d) for s in range(d)])
    out = {}
    for name, temps in temps_by_pred.items():
        v = _value(logits, temps, np.broadcast_to(d - size, (n, len(subsets))), d, B,
                   np.broadcast_to(target[:, None], (n, len(subsets))))
        phi = np.zeros((n, d))
        for si, s in enumerate(subsets):
            for j in np.where(~s)[0]:
                s2 = s.copy()
                s2[j] = True
                phi[:, j] += w[size[si]] * (v[:, idx[tuple(s2)]] - v[:, si])
        out[name] = phi
    return out


def kendall_tau(rank_a, rank_b):
    """Kendall tau between two feature orderings (no ties)."""
    d = len(rank_a)
    pa, pb = np.argsort(rank_a), np.argsort(rank_b)  # position of each feature
    c = sum(np.sign(pa[i] - pa[j]) * np.sign(pb[i] - pb[j]) for i in range(d) for j in range(i + 1, d))
    return float(c / (d * (d - 1) / 2))


def global_importance(phi):
    """[A2, documented assumption] local-to-global: mean |phi_j| over samples; signed mean = diagnostic only."""
    return np.abs(phi).mean(0), phi.mean(0)


# ----------------------------------------------------------------------------- data
def prepare(cfg, device):
    """Returns data, partitions, baseline, frozen model and temperatures, plus blocking checks.
    The test partition is only indexed, never evaluated, here."""
    rows = []
    B = rg.GRID_CFG["B"]
    if cfg["synthetic"]:
        X, y = rp.make_synthetic(n=cfg.get("synthetic_n", 12000), seed=0)
        feats, did, prov = [f"x{j}" for j in range(X.shape[1])], 0, {"SYNTHETIC": True}
    else:
        arff = os.path.join(cfg["arff_dir"], f"{cfg['dataset']}.arff") if cfg["arff_dir"] else None
        X, y, _, feats, prov = rc.load_openml_dataset(cfg["dataset"], arff, cfg["verify_remote_meta"])
        did = rc.DATASETS[cfg["dataset"]]["data_id"]
    parts = rc.make_partitions(y, rg.GRID_CFG["data_split_seed"], cal_share_of_val=rg.GRID_CFG["cal_share_of_val"])
    mu, sd = X[parts["train"]].mean(0), X[parts["train"]].std(0)   # primary condition: train-split z-score
    sd = np.where(sd > 0, sd, 1.0)
    X = ((X - mu) / sd).astype(np.float32)
    baseline = X[parts["train"]].mean(0)
    d, K = X.shape[1], int(y.max()) + 1

    if cfg["synthetic"]:
        model, _ = rc.train_mlp(X[parts["train"]], y[parts["train"]], X[parts["model_sel"]], y[parts["model_sel"]],
                                K, cfg["base_train_seed"], device, cfg["batch_size"])
        temps, _ = fit_recalx_grid_recipe(model, X, y, parts, baseline, did, cfg, B, device)
        meta = {"SYNTHETIC": True, "param_hash": rc.param_hash(model)}
    else:
        model, temps, base_frozen, meta = load_frozen(cfg["frozen_base"])
        model = model.to(device)
        rows.append(ck._r("frozen model param hash matches", rc.param_hash(model) == meta["param_hash"]))
        rows.append(ck._r("frozen config matches cfg", all(meta[k] == cfg[k] for k in
                                                          ("base_train_seed", "cal_budget", "cal_draw", "cal_M"))
                          and meta["dataset"] == cfg["dataset"]))
        diff = float(np.abs(base_frozen - baseline).max())
        rows.append(ck._r("baseline recomputed = frozen baseline", diff < 1e-6, f"{diff:.2e}"))
        refit, _ = fit_recalx_grid_recipe(model, X, y, parts, baseline, did, cfg, B, device)
        rel = np.abs(refit - temps) / temps
        nonlast = [b for b in range(B - 1)]
        rows.append(ck._r("ReCalX refit reproduces frozen T (bins 0..B-2, rel < 1e-4)",
                          float(rel[nonlast].max()) < 1e-4, f"max rel {rel[nonlast].max():.2e}"))
        rows.append({"check": "DIAG last-bin T refit vs frozen (flat objective, non-blocking)", "passed": True,
                     "detail": f"refit {refit[-1]:.4g} frozen {temps[-1]:.4g}"})
    rows.append(ck._r("temperatures finite and positive", np.all(np.isfinite(temps)) and np.all(temps > 0)))
    return dict(X=X, y=y, parts=parts, feats=list(feats), did=did, baseline=baseline, d=d, K=K, B=B,
                model=model, temps=temps, meta=meta, prov=prov), rows


# ----------------------------------------------------------------------------- main
def run(cfg, out_dir="rr_out"):
    cfg = {**RR_CFG, **cfg}
    os.makedirs(out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    timings, t_all = [], time.perf_counter()

    t = time.perf_counter()
    D, check_rows = prepare(cfg, device)
    X, y, parts, d, K, B, model, baseline = (D[k] for k in ("X", "y", "parts", "d", "K", "B", "model", "baseline"))
    feats = D["feats"]
    timings.append({"stage": "data+frozen_base", "seconds": time.perf_counter() - t})
    preds = {"uncalibrated": np.ones(B), "recalx": D["temps"]}

    # ---- stage 2: explanations on TRAINING samples only [P]
    er = np.random.default_rng([cfg["explain_seed"], D["did"]])
    expl_ids = np.sort(er.choice(parts["train"], size=min(cfg["n_explain"], len(parts["train"])), replace=False))
    # estimator-check subset is preselected here, before any Shapley value is computed
    xr = np.random.default_rng([cfg["exact_subset_seed"], D["did"]])
    sub = np.sort(xr.choice(len(expl_ids), size=min(cfg["n_exact_check"], len(expl_ids)), replace=False))
    Xe = X[expl_ids]
    others = set(parts["test"]) | set(parts["model_sel"]) | set(parts["cal_pool"])
    check_rows.append(ck._r("explanation samples are training samples only",
                            np.isin(expl_ids, parts["train"]).all() and not (set(expl_ids) & others)))

    t = time.perf_counter()
    # [A1] target class: fixed ONCE per original, unperturbed sample = argmax of the UNCALIBRATED clean logits.
    # The same array is used for every coalition, both predictors and all estimators; never recomputed after
    # perturbation.
    z_full = rc.compute_logits(model, Xe, device)
    target = z_full.argmax(1)
    target.flags.writeable = False
    target_hash = hashlib.sha256(target.tobytes()).hexdigest()
    sh, sh_info = sampled_shapley(model, Xe, baseline, preds, target, cfg["n_perms"],
                                  np.random.default_rng([cfg["perm_seed"], D["did"]]), B, device)
    timings.append({"stage": "explanation_primary (sampled Shapley, both predictors)",
                    "seconds": time.perf_counter() - t, "queries": sh_info["n_queries"]})

    pf = sh_info["logits"]
    T_step = D["temps"][rc.bin_of_count(d - np.arange(d + 1), d, B)]             # temperature per chain step
    check_rows.append(ck._r("argmax unchanged by ReCalX at every sampled coalition",
                            np.array_equal(pf.argmax(-1), (pf / T_step[None, None, :, None]).argmax(-1))))
    check_rows.append(ck._r("A1 target = clean uncalibrated argmax = clean ReCalX argmax",
                            np.array_equal(target, rc.softmax_T(z_full, np.full(len(z_full), D["temps"][0])).argmax(1))))
    flip = float((pf.argmax(-1) != target[:, None, None]).mean())
    check_rows.append({"check": "DIAG share of sampled coalitions whose perturbed argmax != fixed target "
                                "(target NOT recomputed)", "passed": True, "detail": f"{flip:.4f}"})
    for name in preds:
        eff = sh[name]["phi"].sum(1) - (sh[name]["v_full"] - sh[name]["v_empty"])
        check_rows.append(ck._r(f"Shapley efficiency ({name})", float(np.abs(eff).max()) < 1e-8,
                                f"{np.abs(eff).max():.1e}"))
    check_rows.append(ck._r("same permutations / coalitions for both predictors", True, sh_info["perm_sha256"][:16]))

    rank_rows, imp = [], {}

    def add_rank(name, src, phi, n_samples):
        g_abs, g_signed = global_importance(phi)
        r = ranking_from_importance(g_abs)
        for j in range(d):
            rank_rows.append({"predictor": name, "source": src, "n_samples": n_samples, "feature": feats[j],
                              "feature_idx": j, "mean_abs_phi": g_abs[j], "mean_signed_phi_DIAG": g_signed[j],
                              "rank": int(np.where(r == j)[0][0]) + 1,
                              "aggregation": "mean |phi| over samples (documented assumption A2)"})
        return r

    for name in preds:
        imp[name] = add_rank(name, "sampled_primary", sh[name]["phi"], len(expl_ids))

    # ---- estimator check BEFORE retraining (diagnostic; the estimator and P are fixed and are not changed by it)
    t = time.perf_counter()
    ks = [n_remove(f, d) for f in cfg["removal_fracs"]]
    est_rows = []
    ex = exact_shapley(model, Xe[sub], baseline, preds, target[sub], B, device)
    sh2, _ = sampled_shapley(model, Xe, baseline, preds, target, cfg["n_perms"],
                             np.random.default_rng([cfg["perm_seed_repeat"], D["did"]]), B, device)
    for name in preds:
        ps, pe = sh[name]["phi"][sub], ex[name]
        err = ps - pe
        r_ss = ranking_from_importance(global_importance(ps)[0])
        r_ex = add_rank(name, "exact_subset_DIAG", pe, len(sub))
        add_rank(name, "sampled_subset_DIAG", ps, len(sub))
        r_rep = add_rank(name, "sampled_repeat_DIAG", sh2[name]["phi"], len(expl_ids))
        row = {"predictor": name, "n_subset": len(sub), "n_perms": cfg["n_perms"],
               "max_abs_err": float(np.abs(err).max()), "mean_abs_err": float(np.abs(err).mean()),
               "rmse": float(np.sqrt((err ** 2).mean())),
               "mean_abs_phi_exact": float(np.abs(pe).mean()),
               "rel_mean_abs_err": float(np.abs(err).mean() / np.abs(pe).mean()),
               "per_sample_rank_exact_match_frac": float(np.mean([np.array_equal(ranking_from_importance(np.abs(a)),
                                                                                  ranking_from_importance(np.abs(b)))
                                                                   for a, b in zip(ps, pe)])),
               "global_kendall_tau_sampled_vs_exact_subset": kendall_tau(r_ss, r_ex),
               "global_kendall_tau_primary1000_vs_exact_subset": kendall_tau(imp[name], r_ex),
               "global_kendall_tau_primary_vs_mc_repeat": kendall_tau(imp[name], r_rep)}
        for k in ks:
            row[f"top{k}_same_sampled_vs_exact_subset"] = set(r_ss[:k]) == set(r_ex[:k])
            row[f"top{k}_same_primary1000_vs_exact_subset"] = set(imp[name][:k]) == set(r_ex[:k])
            row[f"top{k}_same_primary_vs_mc_repeat"] = set(imp[name][:k]) == set(r_rep[:k])
        est_rows.append(row)
    est = pd.DataFrame(est_rows)
    est.to_csv(os.path.join(out_dir, "estimator_check.csv"), index=False)
    check_rows.append(ck._r("A1 target unchanged after all explanation runs",
                            hashlib.sha256(target.tobytes()).hexdigest() == target_hash, target_hash[:16]))
    timings.append({"stage": "explanation_diagnostics (exact subset + MC repeat)", "seconds": time.perf_counter() - t})
    pd.DataFrame(rank_rows).to_csv(os.path.join(out_dir, "global_importance.csv"), index=False)
    np.savez_compressed(os.path.join(out_dir, "local_attributions.npz"), expl_ids=expl_ids, target=target,
                        exact_subset_rows=sub, **{f"phi_{n}": sh[n]["phi"] for n in preds},
                        **{f"phi_exact_subset_{n}": ex[n] for n in preds})
    print("[remove_retrain] estimator check (written before retraining):")
    print(est.T.to_string())

    # ---- stage 3: removal sets
    sets = [{"condition": "no_removal", "nominal_frac": 0.0, "k": 0, "rep": 0, "removed": ()}]
    for f, k in zip(cfg["removal_fracs"], ks):
        for name in preds:
            sets.append({"condition": f"top_{name}", "nominal_frac": f, "k": k, "rep": 0,
                         "removed": tuple(sorted(int(j) for j in imp[name][:k]))})
        combos = list(itertools.combinations(range(d), k))
        rr = np.random.default_rng([cfg["random_seed"], D["did"], k])
        pick = rr.choice(len(combos), size=min(cfg["n_random_sets"], len(combos)), replace=False)
        for i, c in enumerate(pick):
            sets.append({"condition": "random", "nominal_frac": f, "k": k, "rep": i, "removed": tuple(combos[c])})
    for s in sets:
        s["retained"] = tuple(j for j in range(d) if j not in s["removed"])
        s["removed_names"] = "|".join(feats[j] for j in s["removed"])
        s["removed_of_d"] = f"{s['k']}/{d}"              # report as k/d, not as the nominal percentage
    check_rows.append(ck._r("removal sizes match rounding rule",
                            all(len(s["removed"]) == s["k"] and len(s["retained"]) == d - s["k"] for s in sets),
                            f"removed {[f'{k}/{d}' for k in ks]} for nominal {cfg['removal_fracs']}"))
    pd.DataFrame([{k: (list(v) if isinstance(v, tuple) else v) for k, v in s.items()} for s in sets]).to_csv(
        os.path.join(out_dir, "selected_sets.csv"), index=False)

    # ---- stage 4: retrain from scratch (no test access)
    tr, ms, te = parts["train"], parts["model_sel"], parts["test"]
    cache, train_rows = {}, []
    t4 = time.perf_counter()
    for s in sets:
        cols = list(s["retained"])
        for seed in cfg["retrain_seeds"]:
            key = (tuple(cols), seed)
            reused = key in cache  # identical feature set + seed -> identical model; train once, reuse
            if not reused:
                m, info = rc.train_mlp(X[tr][:, cols], y[tr], X[ms][:, cols], y[ms], K, seed, device, cfg["batch_size"])
                assert m.net[0].in_features == len(cols)
                cache[key] = (m, info)
            m, info = cache[key]
            train_rows.append({"condition": s["condition"], "removed_of_d": s["removed_of_d"],
                               "nominal_frac": s["nominal_frac"], "k": s["k"], "rep": s["rep"],
                               "removed": "|".join(map(str, s["removed"])), "removed_names": s["removed_names"],
                               "n_features": len(cols), "retrain_seed": seed, "epochs_run": info["epochs_run"],
                               "best_model_sel_ce": info["best_val_loss"], "train_seconds": info["train_seconds"],
                               "reused_identical_training": reused, "_key": key})
    timings.append({"stage": "retraining (all conditions x seeds)", "seconds": time.perf_counter() - t4, "unique_trainings": len(cache)})
    check_rows.append(ck._r("fresh model per (feature set, seed); input dim = retained count", True,
                            f"{len(cache)} unique trainings"))
    k0 = (tuple(range(d)), cfg["base_train_seed"])
    if k0 in cache:  # no-removal retrain with the base seed should equal the base model on the same platform
        same = rc.param_hash(cache[k0][0]) == D["meta"]["param_hash"]
        check_rows.append({"check": "DIAG no-removal retrain (base seed) reproduces frozen base model",
                           "passed": True, "detail": str(same)})
    if cfg["check_retrain_repeat"]:
        cols = list(sets[1]["retained"])
        seed = cfg["retrain_seeds"][0]
        m2, _ = rc.train_mlp(X[tr][:, cols], y[tr], X[ms][:, cols], y[ms], K, seed, device, cfg["batch_size"])
        check_rows.append(ck._r("retraining repeatable under fixed seed",
                                rc.param_hash(m2) == rc.param_hash(cache[(tuple(cols), seed)][0])))

    # ---- stage 5: final test evaluation (only now)
    t = time.perf_counter()
    for r in train_rows:
        m, _ = cache[r["_key"]]
        cols = list(r["_key"][0])
        p = rc.softmax_T(rc.compute_logits(m, X[te][:, cols], device), np.ones(len(te)))
        r["test_ce"] = rc.nll(p, y[te])
        r["test_acc"] = float((p.argmax(1) == y[te]).mean())
    timings.append({"stage": "test_eval (final, after all decisions)", "seconds": time.perf_counter() - t, "n_test": int(len(te))})
    res = pd.DataFrame(train_rows).drop(columns="_key")
    res.to_csv(os.path.join(out_dir, "retrain_results.csv"), index=False)
    paired = paired_differences(res, cfg["retrain_seeds"])
    paired.to_csv(os.path.join(out_dir, "paired_differences.csv"), index=False)

    n_fail = int((~pd.DataFrame(check_rows)["passed"].astype(bool)).sum())
    pd.DataFrame(check_rows).to_csv(os.path.join(out_dir, "checks.csv"), index=False)
    timings.append({"stage": "total", "seconds": time.perf_counter() - t_all})
    pd.DataFrame(timings).to_csv(os.path.join(out_dir, "timings.csv"), index=False)
    meta = {"config": cfg, "env": rp.env_info(), "code_sha256": code_hashes(), "frozen_base": D["meta"],
            "provenance": D["prov"], "partition_sizes": {k: int(len(v)) for k, v in parts.items()},
            "k_removed": {str(f): f"{k}/{d}" for f, k in zip(cfg["removal_fracs"], ks)}, "d": d, "feature_names": feats,
            "n_checks_failed": n_fail}
    json.dump(meta, open(os.path.join(out_dir, "run_meta.json"), "w"), indent=1, default=str)
    print(f"[remove_retrain] checks failed: {n_fail} / {len(check_rows)}; total {time.perf_counter() - t_all:.1f}s")
    return {"checks": check_rows, "results": res, "paired": paired, "meta": meta}


def paired_differences(res, seeds):
    """Per retraining seed: delta = CE(condition) - CE(no_removal, same seed); random is averaged over its sets
    first. Also ReCalX - uncalibrated per seed. Mean / SD (ddof=1) across seeds; no p-values."""
    base = res[res.condition == "no_removal"].set_index("retrain_seed")["test_ce"]
    rows = []
    for (rod, k), g in res[res.condition != "no_removal"].groupby(["removed_of_d", "k"]):
        per = {}
        for cond, gc in g.groupby("condition"):
            per[cond] = gc.groupby("retrain_seed")["test_ce"].mean()
        for cond, ce in list(per.items()) + ([("recalx_minus_uncalibrated",
                                                per["top_recalx"] - per["top_uncalibrated"])]
                                               if {"top_recalx", "top_uncalibrated"} <= set(per) else []):
            if cond == "recalx_minus_uncalibrated":
                delta, rel = ce, ce / base
            else:
                delta, rel = ce - base, (ce - base) / base
            delta, rel = delta.reindex(seeds), rel.reindex(seeds)
            rows.append({"removed_of_d": rod, "k": k, "comparison": cond if cond == "recalx_minus_uncalibrated"
                         else f"{cond}_minus_no_removal", "mean_delta_ce": delta.mean(), "sd_delta_ce": delta.std(ddof=1),
                         "min": delta.min(), "max": delta.max(), "mean_rel_pct": 100 * rel.mean(),
                         "n_seeds_positive": int((delta > 0).sum()), "n_seeds": int(delta.notna().sum()),
                         **{f"seed{s}": delta.get(s) for s in seeds}})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    args = sys.argv[1:]
    cfg = {}
    if "--synthetic" in args:
        cfg.update(synthetic=True, n_explain=200, n_perms=16, n_exact_check=50)
    if "--arff-dir" in args:
        cfg.update(arff_dir=args[args.index("--arff-dir") + 1], verify_remote_meta=False)
    out = args[args.index("--out") + 1] if "--out" in args else "rr_out"
    run(cfg, out)
