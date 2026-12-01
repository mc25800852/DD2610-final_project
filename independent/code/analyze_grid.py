"""Analysis of grid outputs. Supplementary metrics only (NLL, Brier, ECE15); NOT the paper's CE_KL.

Unit of replication = one (train_seed, draw) run; bins and masks are never treated as independent runs.
Usage: python analyze_grid.py grid_out
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

METRICS = ["nll", "brier", "ece15"]
RUN = ["dataset", "M", "budget", "train_seed", "draw"]
ORDER = ["uncalibrated", "ts_clean", "ts_pooled", "recalx"]


def run_level(res):
    p = res[res.split == "test_perturbed"]
    agg = p.groupby(RUN + ["method"])[METRICS].agg(["mean", "max"])
    agg.columns = [f"{m}_{'avg' if a == 'mean' else 'max'}" for m, a in agg.columns]
    clean = res[res.split == "test_clean"].set_index(RUN + ["method"])[METRICS].add_prefix("clean_")
    return agg.join(clean).reset_index()


def run_level_excl_last_bin(res, B=10):
    """SUPPLEMENTARY ONLY: AVG/MAX over bins 0..B-2, i.e. excluding the last bin (lambda >= 0.9).
    For d=7 (Electricity) that bin is exactly the fully perturbed input; for d=10 (Credit) it holds k in {9,10}."""
    return run_level(res[res.bin < B - 1])


def last_bin_inspection(d, B=10):
    """Inspect the last bin before interpreting its behaviour: what inputs it holds, the class
    proportions, and the fitted probabilities per run."""
    import recalx_core as rc
    tp = pd.read_csv(os.path.join(d, "temps.csv"))
    rows = []
    for ds in tp.dataset.unique():
        des = np.load(os.path.join(d, f"{ds}_design.npz"))
        if "y" not in des:
            return pd.DataFrame([{"note": "design file lacks labels (pre-r3 run); inspection skipped"}])
        y, last = des["y"], des["eval_bin"] == B - 1
        yt = y[des["eval_orig_id"][last]]
        kvals = np.unique(des["eval_n_pert"][last]).tolist()
        prop = np.bincount(yt, minlength=int(y.max()) + 1) / len(yt)
        h_prior = float(-(prop[prop > 0] * np.log(prop[prop > 0])).sum())
        for seed in sorted(tp.train_seed.unique()):
            lg = np.load(os.path.join(d, f"{ds}_seed{int(seed)}_eval_logits.npz"))["eval_logits"][last]
            n_unique_logits = len(np.unique(np.round(lg, 6), axis=0))
            for _, r in tp[(tp.dataset == ds) & (tp.train_seed == seed) & tp.method.isin(["uncalibrated", "recalx", "ts_pooled"])].iterrows():
                T = r[f"T_bin{B - 1}"]
                p = rc.softmax_T(lg, np.full(len(lg), T))[:, -1]
                cal = des[f"cal_d{int(r.draw)}_n{int(r.budget)}"]
                rows.append({"dataset": ds, "train_seed": int(seed), "budget": int(r.budget), "draw": int(r.draw),
                             "M": int(r.M), "method": r.method, "k_values_in_bin": str(kvals),
                             "n_unique_logit_rows": n_unique_logits, "test_class_props": str(prop.round(4).tolist()),
                             "test_prior_entropy_nats": round(h_prior, 5),
                             "cal_class_props": str((np.bincount(y[cal], minlength=len(prop)) / len(cal)).round(4).tolist()),
                             "T_last_bin": T, "p_last_class_min": p.min(), "p_last_class_mean": p.mean(),
                             "p_last_class_max": p.max()})
    return pd.DataFrame(rows)


INTERPRETATION = (
    "Interpretation note (worst-bin NLL): NLL mixes calibration and predictive information. When all\n"
    "features are replaced by the training mean, the input carries no information about the label, so\n"
    "no recalibration can bring NLL below the entropy of the test class distribution (ln 2 = 0.6931 for\n"
    "balanced classes). Worst-bin NLL therefore largely reflects information lost under complete\n"
    "perturbation. It is not a pure calibration-error metric. See last_bin_inspection.csv for the inputs,\n"
    "class proportions and fitted probabilities in that bin.\n")


def summarize(rl, cols):
    g = rl.groupby(["dataset", "M", "budget", "method"])[cols]
    s = g.agg(["mean", "std", "min", "max"]).round(4)
    s.columns = [f"{c}|{a}" for c, a in s.columns]
    return s


def variance_split(rl, col):
    """Between-seed SD of seed means vs mean within-seed SD across draws."""
    out = []
    for key, g in rl.groupby(["dataset", "M", "budget", "method"]):
        seed_means = g.groupby("train_seed")[col].mean()
        within = g.groupby("train_seed")[col].std(ddof=1).mean()
        out.append(dict(zip(["dataset", "M", "budget", "method"], key), metric=col,
                        between_seed_sd=seed_means.std(ddof=1), within_seed_draw_sd=within, n_runs=len(g)))
    return pd.DataFrame(out).round(5)


def paired(rl, col, ref="recalx"):
    piv = rl.pivot_table(index=RUN, columns="method", values=col)
    out = []
    for other in [m for m in ORDER if m != ref]:
        dlt = (piv[ref] - piv[other]).rename("delta").reset_index()
        for key, g in dlt.groupby(["dataset", "M", "budget"]):
            dd = g["delta"].to_numpy()
            out.append(dict(zip(["dataset", "M", "budget"], key), metric=col, comparison=f"{ref} - {other}",
                            mean_delta=dd.mean(), sd_delta=dd.std(ddof=1) if len(dd) > 1 else np.nan,
                            min_delta=dd.min(), max_delta=dd.max(), n_runs=len(dd),
                            n_ref_lower=int((dd < 0).sum())))
    return pd.DataFrame(out).round(5)


def temps_summary(tp):
    rx = tp[tp.method == "recalx"]
    cols = [c for c in tp.columns if c.startswith("T_bin")]
    s = rx.groupby(["dataset", "M", "budget"])[cols].agg(["median", "min", "max"])
    sc = tp[tp.method.isin(["ts_clean", "ts_pooled"])].groupby(["dataset", "M", "budget", "method"])["T_bin0"] \
        .agg(["mean", "std", "min", "max"])
    return s, sc


def plots(res, rl, tp, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p = res[res.split == "test_perturbed"]
    for ds in p.dataset.unique():
        fig, ax = plt.subplots(1, 3, figsize=(15, 4))
        sub = p[(p.dataset == ds) & (p.M == 5) & (p.budget == 200)]
        for m in ORDER:
            g = sub[sub.method == m].groupby("bin")
            for a, met in zip(ax[:2], ["nll", "ece15"]):
                mu, lo, hi = g[met].mean(), g[met].min(), g[met].max()
                a.plot(mu.index / 10, mu.values, marker="o", label=m)
                a.fill_between(mu.index / 10, lo.values, hi.values, alpha=0.15)
                a.set_xlabel("bin left edge (lambda)")
                a.set_ylabel(met)
        ax[0].set_title(f"{ds}: NLL per bin (budget 200, M=5)\nband = min-max over 9 runs", fontsize=10)
        ax[1].set_title("ECE15 per bin (supplementary, not CE_KL)")
        ax[0].legend()
        r = rl[(rl.dataset == ds) & (rl.M == 5)]
        for m in ORDER:
            g = r[r.method == m].groupby("budget")["nll_max"]
            ax[2].errorbar(g.mean().index, g.mean().values, yerr=g.std().values, marker="o", capsize=3, label=m)
        ax[2].set_xscale("log")
        ax[2].set_xlabel("calibration budget (unique cases)")
        ax[2].set_ylabel("max-over-bins NLL (mean ± sd, 9 runs)")
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"plot_{ds}_metrics.png"), dpi=120)
        plt.close(fig)
        fig, a = plt.subplots(figsize=(6, 4))
        rx = tp[(tp.dataset == ds) & (tp.method == "recalx") & (tp.M == 5)]
        cols = [c for c in tp.columns if c.startswith("T_bin")]
        for bud, g in rx.groupby("budget"):
            a.plot(range(len(cols)), g[cols].median().values, marker="o", label=f"budget {bud} (median)")
        a.set_yscale("log")
        a.set_xlabel("bin index (empty bins show T=1)")
        a.set_ylabel("ReCalX temperature")
        a.set_title(f"{ds}: ReCalX temperatures, M=5")
        a.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"plot_{ds}_temps.png"), dpi=120)
        plt.close(fig)


def main(d):
    res = pd.read_csv(os.path.join(d, "results.csv"))
    tp = pd.read_csv(os.path.join(d, "temps.csv"))
    ch = pd.read_csv(os.path.join(d, "checks.csv"))
    out = os.path.join(d, "analysis")
    os.makedirs(out, exist_ok=True)
    rl = run_level(res)
    rl.to_csv(os.path.join(out, "run_level.csv"), index=False)
    cols = [c for c in rl.columns if c.endswith(("_avg", "_max")) or c.startswith("clean_")]
    summ = summarize(rl, cols)
    summ.to_csv(os.path.join(out, "summary.csv"))
    var = pd.concat([variance_split(rl, c) for c in ["nll_avg", "nll_max", "ece15_max"]])
    var.to_csv(os.path.join(out, "variance_split.csv"), index=False)
    pr = pd.concat([paired(rl, c) for c in ["nll_avg", "nll_max", "brier_max", "ece15_max", "clean_nll"]])
    pr.to_csv(os.path.join(out, "paired_differences.csv"), index=False)
    ts, sc = temps_summary(tp)
    ts.to_csv(os.path.join(out, "recalx_temps_by_bin.csv"))
    sc.to_csv(os.path.join(out, "scalar_temps.csv"))
    plots(res, rl, tp, out)
    lbi = last_bin_inspection(d)
    lbi.to_csv(os.path.join(out, "last_bin_inspection.csv"), index=False)
    rlx = run_level_excl_last_bin(res)
    rlx.to_csv(os.path.join(out, "SUPP_run_level_exlast.csv"), index=False)
    summx = summarize(rlx, [c for c in rlx.columns if c.endswith(("_avg", "_max"))])
    summx.to_csv(os.path.join(out, "SUPP_summary_exlast.csv"))
    prx = pd.concat([paired(rlx, c) for c in ["nll_avg", "nll_max", "ece15_max"]])
    prx.to_csv(os.path.join(out, "SUPP_paired_exlast.csv"), index=False)
    blocking = ch[~ch["check"].astype(str).str.startswith("DIAGNOSTIC")]
    with open(os.path.join(out, "report.txt"), "w") as f:
        f.write("SUPPLEMENTARY METRICS ONLY (NLL, Brier, ECE15). The paper's CE_KL estimator is NOT reproduced.\n")
        f.write("MAIN RESULTS INCLUDE ALL NON-EMPTY SEVERITY BINS. Files prefixed SUPP_ exclude the last bin.\n")
        f.write(INTERPRETATION + "\n")
        f.write(f"checks: {int(blocking.passed.sum())}/{len(blocking)} blocking checks passed\n")
        f.write(blocking[~blocking.passed.astype(bool)].to_string() + "\n\n")
        f.write("== mean over 9 runs (3 seeds x 3 draws): perturbed AVG/MAX over bins, clean ==\n")
        f.write(summ[[c for c in summ.columns if c.endswith("|mean") or c.endswith("|std")]].to_string() + "\n\n")
        f.write("== paired differences (recalx - other); negative = recalx lower; n_ref_lower of n_runs ==\n")
        f.write(pr.to_string() + "\n\n== variance split ==\n" + var.to_string() + "\n\n")
        f.write("== last-bin inspection (median over runs per dataset/method) ==\n")
        if "method" in lbi:
            f.write(lbi.groupby(["dataset", "method"])[["T_last_bin", "p_last_class_min", "p_last_class_mean",
                                                        "p_last_class_max", "n_unique_logit_rows"]].median()
                    .round(4).to_string() + "\n" + lbi[["dataset", "k_values_in_bin", "test_class_props",
                                                         "test_prior_entropy_nats"]].drop_duplicates().to_string() + "\n\n")
        f.write("== SUPPLEMENTARY (excluding last bin, lambda >= 0.9) paired differences ==\n" + prx.to_string() + "\n\n")
        f.write("== ReCalX temperatures by bin ==\n" + ts.round(3).to_string() + "\n\n== scalar T ==\n"
                + sc.round(4).to_string() + "\n")
    print(open(os.path.join(out, "report.txt")).read()[:6000])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "grid_out")
