"""Aggregates results/cekl/*.csv as declared in SPEC_CEKL_r0.md (E7, section 5). Written before the real-data results were read."""
import os

import pandas as pd

OUT = os.path.join("..", "results", "cekl")
METHODS = ["uncalibrated", "ts_clean", "ts_pooled", "recalx"]
EST = ["ce_direct", "ce_risk", "direct_h1e-03", "direct_h1e-02", "direct_h2e-02"]
# Main-paper Table 1, MLP rows: (CE_KL avg, CE_KL max). The paper has no pooled-TS condition.
PAPER = {"electricity": {"uncalibrated": (0.0423, 0.1534), "ts_clean": (0.0452, 0.1664), "recalx": (0.0097, 0.0163)},
         "credit": {"uncalibrated": (0.2127, 0.4763), "ts_clean": (0.2638, 0.5961), "recalx": (0.0355, 0.0533)}}

pd.set_option("display.width", 250)
tables, gaps = [], []
for ds in ("electricity", "credit"):
    r = pd.read_csv(os.path.join(OUT, f"{ds}_b200_M5.csv"))
    nbins = r.bin.nunique()
    assert len(r) == 3 * 3 * len(METHODS) * nbins, f"{ds}: incomplete ({len(r)} rows)"
    print(f"== {ds}: {len(r)} rows, {nbins} non-empty bins; NLL matches grid: {r.nll_matches_grid.mean():.3f}; "
          f"selected h on grid edge: {r.h_on_edge.mean():.3f}; all finite: {r[EST].notna().all().all()}")
    print("   selected h counts:", r[r.method.notna()].h_selected.round(6).value_counts().to_dict())
    run = r.groupby(["method", "seed", "draw"])[EST + ["nll"]].agg(["mean", "max"])
    for est in EST:
        for m in METHODS:
            a, x = run.loc[m][(est, "mean")], run.loc[m][(est, "max")]
            p = PAPER[ds].get(m, (None, None))
            tables.append({"dataset": ds, "estimator": est, "method": m, "avg_mean": a.mean(), "avg_sd": a.std(),
                           "max_mean": x.mean(), "max_sd": x.std(), "paper_avg": p[0], "paper_max": p[1]})
    wins = {}
    for est in EST:
        for stat in ("mean", "max"):
            w = run[(est, stat)].unstack("method")
            wins[(est, stat)] = {o: int((w["recalx"] < w[o]).sum()) for o in METHODS if o != "recalx"}
    print("   runs (of 9) in which ReCalX is lower:", {f"{k[0]} {k[1]}": v for k, v in wins.items()})
    base = r[r.method == "uncalibrated"].set_index(["seed", "draw", "bin"])
    for m in METHODS[1:]:
        o = r[r.method == m].set_index(["seed", "draw", "bin"])
        for est in EST:
            gap = (base[est] - o[est]) - (base["nll"] - o["nll"])
            gaps.append({"dataset": ds, "method": m, "estimator": est, "mean_abs_gap": gap.abs().mean(),
                         "max_abs_gap": gap.abs().max()})
    per_bin = r.groupby(["bin", "method"])[["ce_direct", "nll"]].mean().unstack("method")
    per_bin.to_csv(os.path.join(OUT, f"{ds}_per_bin.csv"))
    print(per_bin["ce_direct"][METHODS].round(4).to_string())

t = pd.DataFrame(tables)
t.to_csv(os.path.join(OUT, "summary.csv"), index=False)
g = pd.DataFrame(gaps)
g.to_csv(os.path.join(OUT, "identity_gap.csv"), index=False)
print(t.round(4).to_string(index=False))
print(g.groupby(["dataset", "estimator"])[["mean_abs_gap", "max_abs_gap"]].mean().round(4).to_string())
