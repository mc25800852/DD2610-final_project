"""Prints the r2 rankings, contrasts and diagnostics. Usage: python analyze_rr2.py results/rr2"""
import sys, site, os
sys.path.append(site.getusersitepackages())
import pandas as pd, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
R = sys.argv[1]
pd.set_option("display.width", 260); pd.set_option("display.max_rows", 500); pd.set_option("display.max_colwidth", 110)
rd = lambda f: pd.read_csv(os.path.join(R, f))
g = rd("global_importance.csv")
print("== rankings")
for (ds, b, p), x in g.groupby(["dataset", "base_seed", "predictor"]):
    x = x.sort_values("rank")
    short = [f.replace("NumberOfTime", "T").replace("Number", "N").replace("RevolvingUtilizationOfUnsecuredLines", "Revolv").replace("DaysPastDueNotWorse", "") for f in x.feature]
    print(ds, b, p[:5], " > ".join(f"{n}({v:.3f})" for n, v in zip(short[:7], x.mean_abs_phi[:7])))
pc = rd("primary_contrast.csv")
print("== primary")
print(pc[["dataset", "base_seed", "k", "project_level", "identical_sets", "D_mean", "D_sd_retrain", "n_seeds_positive", "removed_uncalibrated", "removed_recalx"]].round(4).to_string(index=False))
print("== across"); print(rd("across_bases.csv").round(4).to_string(index=False))
d = rd("delta_vs_none.csv")
t = d.pivot_table(index=["dataset", "k"], columns=["condition"], values="mean_delta_ce", aggfunc="mean")
print("== delta vs none (mean over bases)"); print(t.round(4).to_string())
rt = d[d.condition == "random"].groupby(["dataset", "k"])[["min_set", "max_set"]].first(); print(rt.round(4))
c = rd("condition_results.csv")
lv = c.groupby(["dataset", "condition", "k"]).test_ce.mean().unstack("condition")
print("== mean test CE"); print(lv.round(4).to_string())
nn = c[c.condition == "no_removal"].groupby(["dataset", "retrain_seed"]).test_ce.first(); print(nn)
print("== variance"); print(rd("variance_description.csv").round(4).to_string(index=False))
bt = rd("bootstrap_topk.csv")
print("== bootstrap"); print(bt.round(4).to_string(index=False))
print("== uncovered"); print(rd("bootstrap_uncovered_sets.csv").to_string(index=False))
e = rd("estimator_check.csv")
print("== estimator"); cols = ["dataset", "base_seed", "predictor", "mean_abs_err", "rel_mean_abs_err", "tau_sampled_vs_exact_subset", "tau_primary1000_vs_exact_subset"] + [f"top{k}_primary_eq_exact_subset" for k in range(1, 6)]
print(e[cols].round(4).to_string(index=False))
# differing cells
dif = pc[~pc.identical_sets]
print("differing cells", len(dif), "of", len(pc), "; D>0", int((dif.D_mean > 0).sum()), "D<0", int((dif.D_mean < 0).sum()))
print(dif.groupby("dataset").D_mean.agg(["count", "mean", "min", "max"]))
