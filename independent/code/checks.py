"""Essential correctness checks. Each returns (name, passed: bool, detail: str).

`unit_checks()` uses SYNTHETIC inputs only. They are unit tests, not reproduction results.
"""
from __future__ import annotations

import numpy as np

import recalx_core as rc


def _r(name, ok, detail=""):
    return {"check": name, "passed": bool(ok), "detail": str(detail)}


# ----------------------------------------------------------------------------- pipeline checks (real objects)
def check_temperatures(cals):
    bad = {k: c.temps.tolist() for k, c in cals.items() if not (np.all(np.isfinite(c.temps)) and np.all(c.temps > 0))}
    return _r("temperatures positive & finite", not bad, bad or {k: np.round(c.temps, 4).tolist() for k, c in cals.items()})


def check_probabilities(cals, logits, bins):
    worst = 0.0
    for c in cals.values():
        p = c.proba(logits, bins)
        if not np.all(np.isfinite(p)):
            return _r("probabilities finite & sum to 1", False, f"{c.method}: non-finite")
        worst = max(worst, float(np.abs(p.sum(1) - 1).max()))
    return _r("probabilities finite & sum to 1", worst < 1e-9, f"max |sum-1| = {worst:.2e}")


def check_T1_identity(logits):
    a = rc.softmax_T(logits, np.ones(len(logits)))
    z = logits - logits.max(1, keepdims=True)
    b = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    err = float(np.abs(a - b).max())
    return _r("T=1 recovers uncalibrated probabilities", err < 1e-12, f"max abs diff {err:.2e}")


def check_argmax_preserved(cals, logits, bins, tie_tol=1e-9):
    srt = np.sort(logits, axis=1)
    no_tie = (srt[:, -1] - srt[:, -2]) > tie_tol
    ref = logits.argmax(1)
    bad = {c.method: int((c.proba(logits, bins).argmax(1) != ref)[no_tie].sum()) for c in cals.values()}
    return _r("positive temperature preserves predicted class", sum(bad.values()) == 0,
              f"mismatches (ties excluded, {int((~no_tie).sum())} tied rows): {bad}")


def check_params_unchanged(h_before, h_after):
    return _r("classifier parameters unchanged during calibration", h_before == h_after, h_after[:16])


def check_partitions(parts, cal_ids):
    names = list(parts)
    overlaps = {f"{a}&{b}": len(np.intersect1d(parts[a], parts[b]))
                for i, a in enumerate(names) for b in names[i + 1:]}
    ok = all(v == 0 for v in overlaps.values()) and np.isin(cal_ids, parts["cal_pool"]).all() \
        and len(np.unique(cal_ids)) == len(cal_ids)
    return _r("partitions disjoint; calibration ids unique and inside cal_pool", ok,
              {**overlaps, "sizes": {k: len(v) for k, v in parts.items()}})


def check_perturbed_set(pset, X, baseline, ids, copies, d, B):
    keep, orig = pset["keep"], pset["orig_id"]
    x_ok = np.array_equal(pset["x"], rc.apply_perturbation(X[orig], keep, baseline))
    kept_ok = np.array_equal(pset["x"][keep], X[orig][keep])
    cnt_ok = np.array_equal((~keep).sum(1), pset["n_pert"])
    bin_ok = np.array_equal(rc.bin_of_count(pset["n_pert"], d, B), pset["bin"])
    per = {}
    for b in np.unique(pset["bin"]):
        u, c = np.unique(orig[pset["bin"] == b], return_counts=True)
        per[int(b)] = bool(np.array_equal(u, np.sort(ids)) and np.all(c == copies))
    ok = x_ok and kept_ok and cnt_ok and bin_ok and all(per.values())
    return _r("perturbed copies: ids preserved, masks/counts/bins consistent", ok,
              f"x={x_ok} kept={kept_ok} count={cnt_ok} bin={bin_ok} ids_per_bin={all(per.values())} empty_bins={pset['empty_bins']}")


def check_one_bin_equals_pooled(pert_logits, pert_y):
    T_pool, _ = rc.fit_temperature(pert_logits, pert_y)
    # one-bin ReCalX: every sample in bin 0, B = 1, identical inputs and optimiser
    cals, _ = rc.fit_all_calibrators(pert_logits[:1], pert_y[:1], pert_logits, pert_y,
                                     np.zeros(len(pert_y), int), 1)
    T_one = float(cals["recalx"].temps[0])
    return _r("one-bin ReCalX == pooled temperature scaling", abs(T_one - T_pool) < 1e-8,
              f"T_pooled={T_pool:.8f} T_onebin={T_one:.8f}")


# ----------------------------------------------------------------------------- synthetic unit checks
def unit_checks():
    """SYNTHETIC unit tests (not reproduction results)."""
    out = []
    # bins: zero / full perturbation / boundaries
    ok = (rc.bin_of_count(0, 10, 10) == 0 and rc.bin_of_count(10, 10, 10) == 9
          and rc.bin_of_count(1, 10, 10) == 1 and rc.bin_of_count(9, 10, 10) == 9
          and rc.bin_of_count(0, 7, 10) == 0 and rc.bin_of_count(7, 7, 10) == 9)
    empty7 = [b for b in range(10) if not rc.counts_for_bin(b, 7, 10)]
    cover = all(sum(k in rc.counts_for_bin(b, d, 10) for b in range(10)) == 1
                for d in (3, 7, 8, 10, 23) for k in range(d + 1))
    out.append(_r("SYNTH bins: lambda=0 -> first, lambda=1 -> last, boundaries, every count in exactly one bin",
                  ok and cover and empty7 == [3, 6], f"d=7 empty bins {empty7}"))
    X = np.arange(12, dtype=np.float32).reshape(3, 4) + 100
    base = np.zeros(4, np.float32)
    out.append(_r("SYNTH zero perturbation returns x; full perturbation returns baseline",
                  np.array_equal(rc.apply_perturbation(X, np.ones_like(X, bool), base), X)
                  and np.array_equal(rc.apply_perturbation(X, np.zeros_like(X, bool), base), np.zeros_like(X))))
    # temperature recovery: labels drawn from softmax(z / T0)
    rng = np.random.default_rng(0)
    z = rng.normal(0, 3, (20000, 3))
    T0 = 2.5
    p = rc.softmax_T(z, np.full(len(z), T0))
    yy = (rng.random(len(z))[:, None] > np.cumsum(p, 1)).sum(1)
    T_hat, _ = rc.fit_temperature(z, yy)
    out.append(_r("SYNTH fitted T recovers generating temperature", abs(T_hat - T0) < 0.1, f"T0={T0} T_hat={T_hat:.4f}"))
    T_hat2, _ = rc.fit_temperature(z, yy)
    out.append(_r("SYNTH temperature fit deterministic", T_hat == T_hat2))
    # metric sanity
    pp = np.array([[1.0, 0.0], [0.0, 1.0]])
    out.append(_r("SYNTH metrics: perfect prediction -> NLL 0, Brier 0, ECE 0",
                  rc.nll(pp, np.array([0, 1])) < 1e-12 and rc.brier(pp, np.array([0, 1])) == 0
                  and rc.ece(pp, np.array([0, 1])) == 0))
    out.append(_r("SYNTH Brier convention: confident wrong binary prediction = 2",
                  rc.brier(np.array([[1.0, 0.0]]), np.array([1])) == 2.0))
    return out
