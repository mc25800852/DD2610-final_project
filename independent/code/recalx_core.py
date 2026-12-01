"""ReCalX — independent paper-and-appendix-only reimplementation.

Sources: Decker, Tresp, Buettner (NeurIPS 2025) main paper + official appendix ONLY.
No author code, no third-party ReCalX code. Spec references (A/B/C labels) live in SPEC_v0.md.
"""
from __future__ import annotations

import hashlib
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

METHODS = ("uncalibrated", "ts_clean", "ts_pooled", "recalx")


# ----------------------------------------------------------------------------- data
# Project decision (C): dataset identities chosen by the group from the Grinsztajn benchmark
# (App ref [7]). The paper/appendix do not name OpenML IDs; electricity 44120 (numerical) vs 44156
# (categorical) is NOT confirmed by the authors. md5 = OpenML metadata checksum of the ARFF file.
DATASETS = {
    "electricity": {"data_id": 44120, "version": 12, "target": "class", "n_rows": 38474, "n_features": 7,
                    "md5": "b93422d46d9c5beed183267991a58a86",
                    "url": "https://openml.org/data/v1/download/22103245/electricity.arff"},
    "credit": {"data_id": 44089, "version": 2, "target": "SeriousDlqin2yrs", "n_rows": 16714, "n_features": 10,
               "md5": "da006838fdd166cf9cb7b5e1b18316bd",
               "url": "https://openml.org/data/v1/download/22103185/credit.arff"},
}


def _read_arff(text):
    """Minimal dense ARFF reader (numeric + nominal attributes)."""
    names, kinds, rows, in_data = [], [], [], False
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("%"):
            continue
        if in_data:
            rows.append([v.strip().strip("'\"") for v in s.split(",")])
        elif s.lower().startswith("@attribute"):
            rest = s[len("@attribute"):].strip()
            name, typ = rest.rsplit(None, 1) if not rest.endswith("}") else rest.split("{", 1)
            names.append(name.strip().strip("'\""))
            kinds.append("nominal" if rest.endswith("}") else typ.lower())
        elif s.lower().startswith("@data"):
            in_data = True
    return names, kinds, rows


def load_openml_dataset(name, arff_path=None, verify_remote_meta=False):
    """Load a pinned benchmark dataset; verify md5, version, target, shape. No preprocessing (App B.1)."""
    import hashlib as _h
    import urllib.request
    spec = DATASETS[name]
    if arff_path is None:
        with urllib.request.urlopen(spec["url"], timeout=120) as r:
            raw = r.read()
    else:
        raw = open(arff_path, "rb").read()
    prov = {"dataset": name, **{k: spec[k] for k in ("data_id", "version", "target")},
            "md5_file": _h.md5(raw).hexdigest(), "md5_expected": spec["md5"], "source": arff_path or spec["url"]}
    if prov["md5_file"] != spec["md5"]:
        raise ValueError(f"md5 mismatch for {name}: {prov}")
    if verify_remote_meta:
        import json as _j
        with urllib.request.urlopen(f"https://www.openml.org/api/v1/json/data/{spec['data_id']}", timeout=60) as r:
            meta = _j.load(r)["data_set_description"]
        prov["remote_meta"] = {k: meta.get(k) for k in ("name", "version", "default_target_attribute", "md5_checksum")}
        assert int(meta["version"]) == spec["version"] and meta["md5_checksum"] == spec["md5"] \
            and meta["default_target_attribute"] == spec["target"], prov
    names, kinds, rows = _read_arff(raw.decode("utf-8"))
    t = names.index(spec["target"])
    feats = [n for i, n in enumerate(names) if i != t]
    if any(k != "nominal" and k not in ("real", "numeric", "integer") for k in kinds) or \
            any(kinds[i] == "nominal" for i in range(len(names)) if i != t):
        raise TypeError(f"non-numeric features in {name}: {list(zip(names, kinds))}")
    arr = np.array(rows, dtype=object)
    X = arr[:, [i for i in range(len(names)) if i != t]].astype(np.float32)
    classes, y = np.unique(arr[:, t].astype(str), return_inverse=True)
    if X.shape != (spec["n_rows"], spec["n_features"]):
        raise ValueError(f"{name}: shape {X.shape} != expected {(spec['n_rows'], spec['n_features'])}")
    if not np.isfinite(X).all():
        raise ValueError(f"{name}: non-finite feature values")
    prov.update(shape=list(X.shape), classes=[str(c) for c in classes],
                class_counts=np.bincount(y).tolist(), features=feats)
    return X, y.astype(np.int64), classes, feats, prov


def load_table(path, target_col, drop_cols=()):
    """Load CSV/parquet. No preprocessing (App B.1). Non-numeric features raise an error."""
    import pandas as pd
    df = pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)
    if target_col not in df.columns:
        raise KeyError(f"target_col={target_col!r} not in columns {list(df.columns)}")
    feats = [c for c in df.columns if c != target_col and c not in set(drop_cols)]
    non_num = [c for c in feats if not pd.api.types.is_numeric_dtype(df[c])]
    if non_num:
        raise TypeError(f"non-numeric feature columns {non_num}; paper states no preprocessing "
                        "(App B.1) -> confirm dataset variant before encoding anything")
    if df[feats + [target_col]].isna().any().any():
        raise ValueError("missing values present; paper specifies no imputation")
    classes, y = np.unique(df[target_col].to_numpy(), return_inverse=True)
    X = df[feats].to_numpy(dtype=np.float32)
    return X, y.astype(np.int64), classes, feats


def _stratified_split(y, idx, fracs, rng):
    parts = [[] for _ in fracs]
    cum = np.cumsum(fracs)[:-1]
    for c in np.unique(y[idx]):
        ci = rng.permutation(idx[y[idx] == c])
        cuts = np.round(cum * len(ci)).astype(int)
        for p, chunk in zip(parts, np.split(ci, cuts)):
            p.append(chunk)
    return [np.sort(np.concatenate(p)) for p in parts]


def make_partitions(y, seed, fracs=(0.6, 0.1, 0.3), cal_share_of_val=0.5):
    """60/10/30 (App B.1); the 10% validation split is divided into model_sel / cal_pool (project C)."""
    rng = np.random.default_rng(seed)
    tr, va, te = _stratified_split(y, np.arange(len(y)), fracs, rng)
    ms, cp = _stratified_split(y, va, (1 - cal_share_of_val, cal_share_of_val), rng)
    return {"train": tr, "model_sel": ms, "cal_pool": cp, "test": te}


def draw_calibration_ids(y, pool, n, seed):
    """Stratified draw of n unique labeled cases from pool (largest-remainder allocation)."""
    if n > len(pool):
        raise ValueError(f"budget {n} > cal_pool size {len(pool)}")
    rng = np.random.default_rng(seed)
    cls, cnt = np.unique(y[pool], return_counts=True)
    exact = cnt / cnt.sum() * n
    alloc = np.floor(exact).astype(int)
    alloc[np.argsort(-(exact - alloc))[: n - alloc.sum()]] += 1
    out = [rng.choice(pool[y[pool] == c], size=a, replace=False) for c, a in zip(cls, alloc)]
    return np.sort(np.concatenate(out))


# ----------------------------------------------------------------------------- model
class MLP(nn.Module):
    """3 hidden layers x 64, ReLU, dropout 0.2 (App B.1). Layer order is assumption B."""

    def __init__(self, d, k, hidden=64, depth=3, dropout=0.2):
        super().__init__()
        layers, w = [], d
        for _ in range(depth):
            layers += [nn.Linear(w, hidden), nn.ReLU(), nn.Dropout(dropout)]
            w = hidden
        layers.append(nn.Linear(w, k))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_mlp(X_tr, y_tr, X_ms, y_ms, n_classes, seed, device="cpu", batch_size=256,
              lr=1e-3, max_epochs=30, patience=5, diag=False):
    """Adam 1e-3, <=30 epochs, early stopping patience 5 on validation loss (App B.1).
    diag=True additionally logs gradient/parameter norms and validation prediction stats (no RNG use,
    so the trained weights are identical with or without it)."""
    set_seed(seed)
    model = MLP(X_tr.shape[1], n_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xt = torch.as_tensor(X_tr, device=device)
    yt = torch.as_tensor(y_tr, device=device)
    Xv = torch.as_tensor(X_ms, device=device)
    yv = torch.as_tensor(y_ms, device=device)
    g = torch.Generator().manual_seed(seed)
    best, best_state, wait, log = math.inf, None, 0, []
    t0 = time.perf_counter()
    for ep in range(max_epochs):
        model.train()
        perm = torch.randperm(len(Xt), generator=g).to(device)
        tot, gnorms = 0.0, []
        for i in range(0, len(Xt), batch_size):
            b = perm[i:i + batch_size]
            loss = F.cross_entropy(model(Xt[b]), yt[b])
            opt.zero_grad()
            loss.backward()
            if diag:
                gnorms.append(float(torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in model.parameters()))))
            opt.step()
            tot += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            vlog = model(Xv)
            vl = F.cross_entropy(vlog, yv).item()
            vacc = (vlog.argmax(1) == yv).float().mean().item()
        entry = {"epoch": ep, "train_loss": tot / len(Xt), "val_loss": vl, "val_acc": vacc}
        if diag:
            with torch.no_grad():
                pv = torch.softmax(vlog.double(), 1)[:, -1].cpu().numpy()
                h1 = model.net[0](Xv)
            entry.update(
                grad_norm_mean=float(np.mean(gnorms)), grad_norm_max=float(np.max(gnorms)),
                grad_finite=bool(np.all(np.isfinite(gnorms))),
                param_norm=float(torch.sqrt(sum((p.detach() ** 2).sum() for p in model.parameters()))),
                val_frac_pred_last_class=float((vlog.argmax(1) == vlog.shape[1] - 1).float().mean()),
                val_p_last_q=np.quantile(pv, [0.0, 0.05, 0.5, 0.95, 1.0]).round(4).tolist(),
                val_logit_abs_max=float(vlog.abs().max()),
                layer1_preact_abs_max=float(h1.abs().max()),
                layer1_dead_relu_frac=float((h1 <= 0).all(0).float().mean()))
        log.append(entry)
        if vl < best:
            best, wait = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, {"epochs_run": len(log), "best_val_loss": best, "log": log,
                   "train_seconds": time.perf_counter() - t0}


def param_hash(model):
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def compute_logits(model, X, device="cpu", batch=16384):
    model.eval()
    out = [model(torch.as_tensor(X[i:i + batch], device=device)).double().cpu()
           for i in range(0, len(X), batch)]
    return torch.cat(out).numpy() if out else np.zeros((0, 0))


# ----------------------------------------------------------------------------- perturbation
def bin_of_count(n_pert, d, B):
    """Zero-indexed bin of lambda = n_pert/d, exact integer arithmetic: min(floor(k*B/d), B-1).
    Resolves the closed-interval overlap of App B.2 (boundaries -> upper bin; lambda=1 -> last bin)."""
    n_pert = np.asarray(n_pert)
    return np.minimum((n_pert * B) // d, B - 1)


def counts_for_bin(b, d, B):
    return [k for k in range(d + 1) if min((k * B) // d, B - 1) == b]


def sample_masks(n_rows, d, b, B, rng):
    """keep_mask (True = feature kept, i.e. in S). k uniform over admissible counts (assumption B)."""
    ks = counts_for_bin(b, d, B)
    if not ks:
        return None, None
    k = rng.choice(ks, size=n_rows)
    ranks = rng.random((n_rows, d)).argsort(axis=1).argsort(axis=1)
    keep = ranks >= k[:, None]
    return keep, k.astype(np.int64)


def apply_perturbation(X, keep_mask, baseline):
    return np.where(keep_mask, X, baseline[None, :]).astype(np.float32)


def build_perturbed(ids, X, y, baseline, B, copies, rng):
    """For each bin and each original id: `copies` random subsets (Alg. 1 lines 4-7).
    Returns dict of aligned arrays; orig_id is preserved for every copy."""
    d = X.shape[1]
    rows = {k: [] for k in ("orig_id", "copy", "bin", "n_pert", "keep")}
    empty = []
    for b in range(B):
        rid = np.repeat(ids, copies)
        keep, k = sample_masks(len(rid), d, b, B, rng)
        if keep is None:
            empty.append(b)
            continue
        rows["orig_id"].append(rid)
        rows["copy"].append(np.tile(np.arange(copies), len(ids)))
        rows["bin"].append(np.full(len(rid), b))
        rows["n_pert"].append(k)
        rows["keep"].append(keep)
    out = {k: np.concatenate(v) for k, v in rows.items()}
    out["x"] = apply_perturbation(X[out["orig_id"]], out["keep"], baseline)
    out["y"] = y[out["orig_id"]]
    out["empty_bins"] = empty
    return out


# ----------------------------------------------------------------------------- calibration
def softmax_T(logits, T):
    z = np.asarray(logits, dtype=np.float64) / np.asarray(T, dtype=np.float64).reshape(-1, 1)
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(logits, y, init_T=1.0, max_iter=200):
    """T = exp(tau) (positivity, assumption B); L-BFGS on mean CE (App Alg. 1 / B.3)."""
    z = torch.as_tensor(np.asarray(logits), dtype=torch.float64)
    yt = torch.as_tensor(np.asarray(y), dtype=torch.long)
    tau = torch.tensor([math.log(init_T)], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([tau], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-10, tolerance_change=1e-14)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(z / tau.exp(), yt)
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        final = F.cross_entropy(z / tau.exp(), yt).item()
    return float(tau.exp().item()), {"final_ce": final, "n": int(len(yt))}


class Calibrator:
    """Holds one temperature per bin (scalar methods repeat the same value)."""

    def __init__(self, method, temps, B, info=None):
        self.method, self.B = method, B
        self.temps = np.asarray(temps, dtype=np.float64)
        self.info = info or {}

    def proba(self, logits, bins):
        return softmax_T(logits, self.temps[np.asarray(bins)])


def fit_all_calibrators(clean_logits, clean_y, pert_logits, pert_y, pert_bins, B):
    t = {}
    t0 = time.perf_counter()
    t["uncalibrated"] = Calibrator("uncalibrated", np.ones(B), B)
    T, inf = fit_temperature(clean_logits, clean_y)
    t["ts_clean"] = Calibrator("ts_clean", np.full(B, T), B, inf)
    T, inf = fit_temperature(pert_logits, pert_y)
    t["ts_pooled"] = Calibrator("ts_pooled", np.full(B, T), B, inf)
    temps, infos, empty = np.ones(B), {}, []
    for b in range(B):
        m = pert_bins == b
        if not m.any():
            empty.append(b)  # unreachable bin for this d -> T stays 1, flagged
            continue
        temps[b], infos[b] = fit_temperature(pert_logits[m], pert_y[m])
    t["recalx"] = Calibrator("recalx", temps, B, {"per_bin": infos, "empty_bins": empty})
    fit_seconds = time.perf_counter() - t0
    return t, fit_seconds


# ----------------------------------------------------------------------------- metrics (supplementary; NOT CE_KL)
def nll(p, y):
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-300, None))))


def brier(p, y):
    oh = np.zeros_like(p)
    oh[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((p - oh) ** 2, axis=1)))


def ece(p, y, n_bins=15):
    conf = p.max(axis=1)
    pred = p.argmax(axis=1)
    idx = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    tot = 0.0
    for m in range(n_bins):
        s = idx == m
        if s.any():
            tot += s.mean() * abs((pred[s] == y[s]).mean() - conf[s].mean())
    return float(tot)


def evaluate(calibrators, logits, y, bins, B):
    rows = []
    for name, cal in calibrators.items():
        p = cal.proba(logits, bins)
        for b in range(B):
            m = bins == b
            if not m.any():
                continue
            rows.append({"method": name, "bin": b, "n": int(m.sum()), "T": float(cal.temps[b]),
                         "nll": nll(p[m], y[m]), "brier": brier(p[m], y[m]),
                         "ece15": ece(p[m], y[m]), "acc": float((p[m].argmax(1) == y[m]).mean())})
    return rows


# ----------------------------------------------------------------------------- explanation interface
class CalibratedPredictor:
    """Prediction interface for explanation methods. Severity comes from the explicit keep_mask."""

    def __init__(self, model, baseline, calibrator, device="cpu"):
        self.model, self.baseline, self.cal, self.device = model, np.asarray(baseline, np.float32), calibrator, device
        self.d = len(self.baseline)
        self.n_queries = 0

    def predict_proba(self, X, keep_mask):
        X = np.atleast_2d(np.asarray(X, np.float32))
        keep = np.broadcast_to(np.asarray(keep_mask, bool), X.shape)
        xp = apply_perturbation(X, keep, self.baseline)
        logits = compute_logits(self.model, xp, self.device)
        self.n_queries += len(xp)
        bins = bin_of_count((~keep).sum(axis=1), self.d, self.cal.B)
        return self.cal.proba(logits, bins)

    def predict_proba_from_perturbed(self, X_pert, X_orig):
        """For tools that pass perturbed rows (e.g. SHAP). Mask recovered as X_pert == X_orig;
        ambiguous where an original value equals the baseline (treated as kept)."""
        X_pert = np.atleast_2d(np.asarray(X_pert, np.float32))
        keep = (X_pert == np.atleast_2d(np.asarray(X_orig, np.float32))) | (X_pert != self.baseline[None, :])
        return self.predict_proba(X_pert, keep)
