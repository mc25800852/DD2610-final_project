"""KL calibration error estimator (Popordanoska et al., arXiv 2312.08589; ReCalX ref [51]/[20]), binary case.
Protocol: SPEC_CEKL_r0.md. Written from the paper's equations; no code repository or library implementation was consulted.

  python cekl.py test                      unit test (against a naive implementation) + synthetic validation
  python cekl.py real electricity|credit   post-hoc estimate from the saved primary-grid logits
"""
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

H_GRID = [float(h) for h in np.logspace(-4, -1, 10)]   # E3: LOO-maximum-likelihood grid
H_FIXED = [1e-3, 1e-2, 2e-2]                            # E4: declared sensitivity
EPS = 1e-12                                             # E5
OUT = os.path.join("..", "results", "cekl")


def _hs():
    hs = list(H_GRID)
    for h in H_FIXED:
        if not any(math.isclose(h, g, rel_tol=1e-9) for g in hs):
            hs.append(h)
    return hs


def estimate(g1, y, hs=None, chunk=512):
    """g1: predicted probability of class 1, y: 0/1 labels. Returns one dict per bandwidth.
    Identical predictions are grouped (exact, only faster). Leave-one-out: sample h never uses itself."""
    hs = _hs() if hs is None else hs
    g1 = np.clip(np.asarray(g1, np.float64), EPS, 1 - EPS)
    y = np.asarray(y, np.float64)
    n = len(g1)
    u, inv = np.unique(g1, return_inverse=True)
    c = torch.from_numpy(np.bincount(inv, minlength=len(u)).astype(np.float64))   # samples per value
    s = torch.from_numpy(np.bincount(inv, weights=y, minlength=len(u)))           # class-1 labels per value
    p = torch.from_numpy(u)
    q = 1 - p
    lp, lq = torch.log(p), torch.log(q)
    U = len(u)
    acc = {h: {"ll": 0.0, "direct": 0.0, "ent": 0.0} for h in hs}
    norm = {h: math.lgamma(2 + 1 / h) - torch.lgamma(p / h + 1) - torch.lgamma(q / h + 1) for h in hs}
    ls1, ls0 = torch.log(s), torch.log(c - s)
    for a0 in range(0, U, chunk):
        a = torch.arange(a0, min(a0 + chunk, U))
        m = torch.outer(lp[a], p) + torch.outer(lq[a], q)           # <g_j, log g_a>
        row = torch.arange(len(a))
        for h in hs:
            logk = m / h + norm[h]                                  # log k_Dir(g_a; alpha_j)
            self_k = logk[row, a].clone()
            logk[row, a] = -math.inf                                # other values only
            off1 = torch.logsumexp(logk + ls1, dim=1)
            off0 = torch.logsumexp(logk + ls0, dim=1)
            den = torch.logaddexp(torch.logaddexp(off1, off0), self_k + torch.log(c[a] - 1))
            acc[h]["ll"] += float((c[a] * (den - math.log(n - 1))).sum())
            for lab in (0, 1):
                cnt = s[a] if lab == 1 else c[a] - s[a]             # samples with this value and label
                has = cnt > 0
                if not bool(has.any()):
                    continue
                num1 = torch.logaddexp(off1, self_k + torch.log(torch.clamp(s[a] - lab, min=0)))
                num0 = torch.logaddexp(off0, self_k + torch.log(torch.clamp(c[a] - s[a] - (1 - lab), min=0)))
                le1, le0 = (num1 - den)[has], (num0 - den)[has]
                e1, e0 = torch.exp(le1), torch.exp(le0)
                t1 = torch.where(e1 > 0, e1 * (le1 - lp[a][has]), torch.zeros_like(e1))
                t0 = torch.where(e0 > 0, e0 * (le0 - lq[a][has]), torch.zeros_like(e0))
                h1 = torch.where(e1 > 0, -e1 * le1, torch.zeros_like(e1))
                h0 = torch.where(e0 > 0, -e0 * le0, torch.zeros_like(e0))
                acc[h]["direct"] += float((cnt[has] * (t1 + t0)).sum())
                acc[h]["ent"] += float((cnt[has] * (h1 + h0)).sum())
    nll = float(-np.mean(y * np.log(g1) + (1 - y) * np.log(1 - g1)))
    return [{"h": h, "loo_loglik": acc[h]["ll"] / n, "ce_direct": acc[h]["direct"] / n,
             "ce_risk": nll - acc[h]["ent"] / n, "nll": nll, "n": n, "n_unique": U} for h in hs]


def select(rows):
    """LOO maximum likelihood over H_GRID (E3)."""
    grid = [r for r in rows if any(math.isclose(r["h"], g, rel_tol=1e-9) for g in H_GRID)]
    return max(grid, key=lambda r: r["loo_loglik"])


def naive(g1, y, h):
    """Direct transcription of Eq. 8/9/10 with leave-one-out, loops (for the unit test only)."""
    n = len(g1)
    direct, ent, ll = 0.0, 0.0, 0.0
    for i in range(n):
        logs = []
        for j in range(n):
            if j == i:
                continue
            a1, a0 = g1[j] / h + 1, (1 - g1[j]) / h + 1
            logs.append((math.lgamma(a1 + a0) - math.lgamma(a1) - math.lgamma(a0)
                         + (a1 - 1) * math.log(g1[i]) + (a0 - 1) * math.log(1 - g1[i]), y[j]))
        mx = max(v for v, _ in logs)
        den = sum(math.exp(v - mx) for v, _ in logs)
        e1 = sum(math.exp(v - mx) for v, yy in logs if yy == 1) / den
        e0 = sum(math.exp(v - mx) for v, yy in logs if yy == 0) / den
        ll += mx + math.log(den) - math.log(n - 1)
        for e, gg in ((e1, g1[i]), (e0, 1 - g1[i])):
            if e > 0:
                direct += e * math.log(e / gg)
                ent -= e * math.log(e)
    nll = -sum(yy * math.log(g) + (1 - yy) * math.log(1 - g) for g, yy in zip(g1, y)) / n
    return direct / n, nll - ent / n, ll / n


# ----------------------------------------------------------------------------- synthetic validation (SPEC §4)
def _sig(z):
    return 1 / (1 + np.exp(-z))


def _logit(p):
    return np.log(p / (1 - p))


def synth_case(name, n, rng):
    """returns (prediction g, true conditional eta)"""
    if name == "S1_paper_style":
        eta = _sig(_logit(rng.uniform(1e-6, 1 - 1e-6, n)) / 0.9)
        return _sig(_logit(eta) / 0.6), eta
    if name == "S2_calibrated":
        eta = _sig(_logit(rng.uniform(1e-6, 1 - 1e-6, n)) / 0.9)
        return eta.copy(), eta
    if name == "S3_near_half":
        eta = rng.uniform(0.45, 0.55, n)
        return _sig(4 * _logit(eta)), eta
    if name == "S4_ties48":
        vals = np.linspace(0.05, 0.95, 48)
        eta = vals[rng.integers(0, 48, n)]
        return _sig(_logit(eta) / 0.6), eta
    if name == "S5_constant":
        return np.full(n, 0.5), np.full(n, 0.5)
    raise KeyError(name)


def true_ce(name):
    g, e = synth_case(name, 4_000_000, np.random.default_rng(999))
    return float(np.mean(e * np.log(e / g) + (1 - e) * np.log((1 - e) / (1 - g))))


def run_tests():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(0)
    worst = 0.0
    for trial, h in itertools_product((0, 1), (1e-3, 1e-2, 0.1)):
        g = rng.uniform(0.01, 0.99, 120)
        if trial:                       # heavy ties
            g = np.round(g, 1).clip(0.1, 0.9)
        y = (rng.uniform(size=120) < g).astype(float)
        r = estimate(g, y, hs=[h], chunk=7)[0]
        d, v, ll = naive(g, y, h)
        worst = max(worst, abs(r["ce_direct"] - d), abs(r["ce_risk"] - v), abs(r["loo_loglik"] - ll))
    print(f"unit test vs naive implementation: max abs diff {worst:.2e}")
    assert worst < 1e-8
    rows = []
    for name in ("S1_paper_style", "S2_calibrated", "S3_near_half", "S4_ties48", "S5_constant"):
        truth = true_ce(name)
        for n in (5014, 11542):
            for rep in range(5):
                rr = np.random.default_rng([7, n, rep])
                g, e = synth_case(name, n, rr)
                y = (rr.uniform(size=n) < e).astype(float)
                t = time.perf_counter()
                res = estimate(g, y)
                sel = select(res)
                row = {"case": name, "n": n, "rep": rep, "truth": truth, "h_selected": sel["h"],
                       "direct": sel["ce_direct"], "risk": sel["ce_risk"], "seconds": time.perf_counter() - t}
                for r in res:
                    if any(math.isclose(r["h"], f, rel_tol=1e-9) for f in H_FIXED):
                        row[f"direct_h{r['h']:.0e}"] = r["ce_direct"]
                rows.append(row)
            print(name, n, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "synthetic.csv"), index=False)
    g = df.groupby(["case", "n"])
    summ = g[["truth", "h_selected", "direct", "risk"] + [c for c in df if c.startswith("direct_h")]].mean()
    for col in ("direct", "risk"):
        summ[f"mae_{col}"] = g.apply(lambda d: (d[col] - d["truth"]).abs().mean())
    summ["tolerance"] = np.maximum(0.1 * summ["truth"], 0.005)
    summ["primary_pass"] = summ["mae_direct"] <= summ["tolerance"]
    summ.to_csv(os.path.join(OUT, "synthetic_summary.csv"))
    pd.set_option("display.width", 250)
    print(summ.round(4).to_string())


def itertools_product(a, b):
    return [(x, y) for x in a for y in b]


# ----------------------------------------------------------------------------- real data (post-hoc)
def run_real(ds, budget=200, M=5, grid_dir=os.path.join("..", "results", "kaggle_grid_primary_std")):
    import recalx_core as rc
    os.makedirs(OUT, exist_ok=True)
    des = np.load(os.path.join(grid_dir, f"{ds}_design.npz"))
    y_eval = des["y"][des["eval_orig_id"]]
    bins = des["eval_bin"]
    temps = pd.read_csv(os.path.join(grid_dir, "temps.csv"))
    res = pd.read_csv(os.path.join(grid_dir, "results.csv"))
    res = res[(res.dataset == ds) & (res.budget == budget) & (res.M == M) & (res.split == "test_perturbed")]
    out_path = os.path.join(OUT, f"{ds}_b{budget}_M{M}.csv")
    done = pd.read_csv(out_path).to_dict("records") if os.path.exists(out_path) else []
    have = {(r["seed"], r["draw"], r["method"], r["bin"]) for r in done}
    rows = done
    for seed in (0, 1, 2):
        logits = np.load(os.path.join(grid_dir, f"{ds}_seed{seed}_eval_logits.npz"))["eval_logits"]
        for method in ("uncalibrated", "ts_clean", "ts_pooled", "recalx"):
            for draw in (0, 1, 2):
                tr = temps[(temps.dataset == ds) & (temps.train_seed == seed) & (temps.budget == budget)
                           & (temps.draw == draw) & (temps.M == M) & (temps.method == method)]
                assert len(tr) == 1
                for b in sorted(np.unique(bins).tolist()):
                    if (seed, draw, method, b) in have:
                        continue
                    if method == "uncalibrated" and draw > 0:          # identical predictions for every draw
                        src = next(r for r in rows if (r["seed"], r["draw"], r["method"], r["bin"]) == (seed, 0, method, b))
                        rows.append({**src, "draw": draw})
                        continue
                    m = bins == b
                    T = float(tr[f"T_bin{b}"].iloc[0])
                    P = rc.softmax_T(logits[m], np.full(int(m.sum()), T))
                    yb = y_eval[m]
                    nll_ref = float(res[(res.train_seed == seed) & (res.draw == draw) & (res.method == method)
                                        & (res.bin == b)]["nll"].iloc[0])
                    nll_raw = rc.nll(P, yb)
                    t = time.perf_counter()
                    est = estimate(P[:, 1], yb)
                    sel = select(est)
                    row = {"dataset": ds, "seed": seed, "draw": draw, "method": method, "bin": b, "T": T,
                           "n": int(m.sum()), "n_unique": sel["n_unique"], "h_selected": sel["h"],
                           "h_on_edge": bool(sel["h"] <= H_GRID[0] * 1.0001 or sel["h"] >= H_GRID[-1] * 0.9999),
                           "ce_direct": sel["ce_direct"], "ce_risk": sel["ce_risk"], "nll": nll_raw,
                           "nll_matches_grid": bool(abs(nll_raw - nll_ref) < 1e-6),
                           "seconds": time.perf_counter() - t}
                    for r in est:
                        if any(math.isclose(r["h"], f, rel_tol=1e-9) for f in H_FIXED):
                            row[f"direct_h{r['h']:.0e}"] = r["ce_direct"]
                    rows.append(row)
                    pd.DataFrame(rows).to_csv(out_path, index=False)
                    print(ds, seed, draw, method, b, f"{row['ce_direct']:.4f} h={row['h_selected']:.1e} "
                          f"U={row['n_unique']} {row['seconds']:.1f}s", flush=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print("DONE", ds)


if __name__ == "__main__":
    if sys.argv[1] == "test":
        run_tests()
    else:
        run_real(sys.argv[2])
