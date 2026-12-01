"""Positive inverse-temperature calibration and grouped cross-validation.

This module implements the extension, not the isolated paper-only reproduction.
All logarithms are natural. Fixed logits are never trained by the calibrators.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logsumexp, softmax
from sklearn.model_selection import StratifiedKFold

BOUNDS = (0.2, 20.0)  # Matches official temperature bounds T in [0.05, 5].
ALPHAS = (0.0, 0.001, 0.01, 0.1, 1.0, 10.0, float("inf"))
METHODS = ("Uncalibrated", "Clean TS", "Pooled TS", "ReCalX", "Shrinkage")

def nll(logits, labels, beta=1.0):
    z = np.asarray(logits, dtype=np.float64) * np.asarray(beta)[..., None]
    return float(np.mean(logsumexp(z, axis=-1) -
                         np.take_along_axis(z, np.asarray(labels)[..., None], axis=-1)[..., 0]))

def derivatives(beta, logits, labels):
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=int)
    if z.shape[1] == 2:
        d = z[:, 1] - z[:, 0]
        p = expit(beta * d)
        return float(np.mean(d * (p - y))), float(np.mean(d*d*p*(1-p)))
    p = softmax(beta*z, axis=1)
    mu = np.sum(p*z, axis=1)
    return float(np.mean(mu-z[np.arange(len(y)), y])), float(np.mean(np.sum(p*(z-mu[:,None])**2,axis=1)))

def fit_beta(logits, labels, alpha=0.0, target=1.0, bounds=BOUNDS):
    """Unique bounded minimizer when alpha>0; a convex NLL fit when alpha=0."""
    lo, hi = bounds
    def g(b):
        return derivatives(b, logits, labels)[0] + alpha*(b-target)
    if g(lo) >= 0:
        return float(lo)
    if g(hi) <= 0:
        return float(hi)
    return float(brentq(g, lo, hi, xtol=1e-10))

def fit_bins(bank, labels, alpha=0.0):
    """bank: [unique cases, severity levels, repeats, classes]."""
    z = np.asarray(bank, dtype=np.float64)
    y = np.asarray(labels)
    n, levels, repeats, classes = z.shape
    yy = np.repeat(y, repeats)
    pooled = fit_beta(z.reshape(-1, classes), np.repeat(y, levels*repeats))
    if np.isinf(alpha):
        return np.full(levels, pooled), pooled
    values = [fit_beta(z[:, b].reshape(-1, classes), yy, alpha, pooled)
              for b in range(levels)]
    return np.asarray(values), pooled

def bank_loss(bank, y, beta):
    z = np.asarray(bank)
    expanded = np.broadcast_to(np.asarray(y)[:,None,None], z.shape[:-1])
    return nll(z, expanded, np.broadcast_to(np.asarray(beta)[None,:,None], z.shape[:-1]))

def choose_alpha(bank, labels, seed=0, candidates=ALPHAS, folds=3):
    """Split ORIGINAL cases: all severities and repeats of a case stay together.

    The pooled target is refitted in every training fold. Neither validation
    labels nor the final test set enter any fit used to score that fold.
    """
    y = np.asarray(labels)
    scores = np.zeros(len(candidates))
    counts = np.bincount(y)
    folds = min(folds, int(counts[counts>0].min()))
    if folds < 2:
        raise ValueError("Calibration cases do not support stratified CV.")
    split = StratifiedKFold(folds, shuffle=True, random_state=seed)
    audit = []
    for train, valid in split.split(np.zeros(len(y)), y):
        assert not np.intersect1d(train, valid).size
        audit.append({"n_fit_cases":len(train),"n_validation_cases":len(valid)})
        for j, a in enumerate(candidates):
            b, _ = fit_bins(bank[train], y[train], a)
            scores[j] += bank_loss(bank[valid], y[valid], b)/folds
    # A fixed ordering resolves ties; test performance never enters selection.
    winner = int(np.argmin(scores))
    return float(candidates[winner]), [
        {"alpha":"pooled" if np.isinf(a) else float(a), "cv_nll":float(s)}
        for a,s in zip(candidates,scores)], audit

def fit_methods(bank, labels, seed=0):
    z = np.asarray(bank)
    y = np.asarray(labels)
    levels, repeats, classes = z.shape[1:]
    clean = fit_beta(z[:,0].reshape(-1,classes), np.repeat(y,repeats))
    independent, pooled = fit_bins(z,y,0)
    alpha, cv, audit = choose_alpha(z,y,seed)
    shrink, _ = fit_bins(z,y,alpha)
    methods = {"Uncalibrated":np.ones(levels), "Clean TS":np.full(levels,clean),
               "Pooled TS":np.full(levels,pooled), "ReCalX":independent,
               "Shrinkage":shrink}
    return methods, {"selected_alpha":"pooled" if np.isinf(alpha) else alpha,
                     "cv":cv,"fold_audit":audit}

def probability_metrics(logits, labels, beta):
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=int)
    p = softmax(z*np.asarray(beta)[...,None],axis=-1)
    target = np.eye(z.shape[-1])[y]
    pred = p.argmax(-1); conf = p.max(-1); correct = pred==y
    ece = 0.0; ece_kl = 0.0
    for j in range(15):
        keep = (conf>=j/15)&((conf<(j+1)/15) if j<14 else (conf<=1))
        if not keep.any():
            continue
        acc = float(correct[keep].mean())
        ece += keep.mean()*abs(float(conf[keep].mean())-acc)
        q = np.clip(conf[keep],1e-12,1-1e-12)
        # Histogram plug-in diagnostic, NOT the paper's consistent KL estimator.
        val = np.zeros_like(q)
        if acc>0: val += acc*np.log(acc/q)
        if acc<1: val += (1-acc)*np.log((1-acc)/(1-q))
        ece_kl += float(val.sum())/len(y)
    return {"nll":nll(z,y,beta), "brier":float(np.mean(np.sum((p-target)**2,axis=-1))),
            "ece":float(ece), "histogram_kl":float(ece_kl),
            "accuracy":float(correct.mean())}

def self_test():
    rng = np.random.default_rng(8)
    z = rng.normal(size=(80,3)); y = rng.integers(0,3,80)
    h = 1e-4; b = .8
    grad, curvature = derivatives(b,z,y)
    numeric = (nll(z,y,b+h)-nll(z,y,b-h))/(2*h)
    numeric2 = (nll(z,y,b+h)-2*nll(z,y,b)+nll(z,y,b-h))/h**2
    np.testing.assert_allclose(grad,numeric,atol=1e-7)
    np.testing.assert_allclose(curvature,numeric2,atol=1e-6)
    assert curvature>=0
    bank=rng.normal(size=(60,4,2,3)); y=rng.integers(0,3,60)
    a,pool=fit_bins(bank,y,0)
    c,_=fit_bins(bank,y,1e8)
    np.testing.assert_allclose(c,pool,atol=1e-6)
    for j in range(4):
        assert nll(bank[:,j].reshape(-1,3),np.repeat(y,2),a[j]) <= nll(bank[:,j].reshape(-1,3),np.repeat(y,2),1)+1e-9
    assert np.array_equal(z.argmax(1),(z*fit_beta(z,np.arange(80)%3)).argmax(1))
    return {"finite_difference_gradient":True,"convex_curvature":True,
            "pooled_limit":True,"unregularized_limit":True,"class_rank_preserved":True}
