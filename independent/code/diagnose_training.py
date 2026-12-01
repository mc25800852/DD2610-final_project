"""Training diagnostics, raw vs train-split standardisation. Uses ONLY the train and model-selection
partitions (no calibration or test data). Usage: python diagnose_training.py [arff_dir] [out_dir]"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

import recalx_core as rc


def standardize(X, train_idx):
    mu, sd = X[train_idx].mean(0), X[train_idx].std(0)
    const = sd == 0
    sd = np.where(const, 1.0, sd)
    return ((X - mu) / sd).astype(np.float32), {"n_constant_features": int(const.sum())}


def main(arff_dir=None, out="diagnostics", datasets=("credit", "electricity"), seeds=(0, 1, 2)):
    os.makedirs(out, exist_ok=True)
    report = {}
    for ds in datasets:
        X, y, classes, feats, prov = rc.load_openml_dataset(ds, os.path.join(arff_dir, f"{ds}.arff") if arff_dir else None)
        p = rc.make_partitions(y, 0)
        tr, ms = p["train"], p["model_sel"]
        prior = np.bincount(y[tr], minlength=len(classes)) / len(tr)
        r = {"classes": prov["classes"],
             "class_props": {k: (np.bincount(y[v], minlength=len(classes)) / len(v)).round(4).tolist()
                             for k, v in (("train", tr), ("model_sel", ms))},
             "constant_prior_model_sel_ce": float(-np.mean(np.log(prior[y[ms]]))),
             "constant_prior_model_sel_acc": float((y[ms] == prior.argmax()).mean()),
             "feature_abs_max_raw": dict(zip(feats, np.abs(X[tr]).max(0).round(2).tolist())),
             "runs": {}}
        Xs, sinfo = standardize(X, tr)
        r["standardization"] = sinfo
        for variant, XX in (("raw", X), ("standardized", Xs)):
            for s in seeds:
                m, info = rc.train_mlp(XX[tr], y[tr], XX[ms], y[ms], len(classes), s, diag=True)
                r["runs"][f"{variant}_seed{s}"] = {"epochs_run": info["epochs_run"], "best_val_loss": info["best_val_loss"],
                                                   "stopped_early": info["epochs_run"] < 30, "log": info["log"]}
        # diag flag must not change the trained weights
        m_a, _ = rc.train_mlp(X[tr], y[tr], X[ms], y[ms], len(classes), 0, diag=False)
        m_b, _ = rc.train_mlp(X[tr], y[tr], X[ms], y[ms], len(classes), 0, diag=True)
        r["diag_flag_preserves_weights"] = rc.param_hash(m_a) == rc.param_hash(m_b)
        report[ds] = r
        plot(ds, r, out)
    with open(os.path.join(out, "training_diagnostics.json"), "w") as f:
        json.dump(report, f, indent=1)
    return report


def plot(ds, r, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for name, run in r["runs"].items():
        ls = "-" if name.startswith("standardized") else "--"
        ep = [e["epoch"] for e in run["log"]]
        ax[0].plot(ep, [e["train_loss"] for e in run["log"]], ls, label=name)
        ax[1].plot(ep, [e["val_loss"] for e in run["log"]], ls, label=name)
        ax[2].plot(ep, [e["grad_norm_mean"] for e in run["log"]], ls, label=name)
    for a in ax[:2]:
        a.axhline(r["constant_prior_model_sel_ce"], color="k", lw=0.8, ls=":", label="constant prior (model_sel)")
    ax[0].set_title(f"{ds}: train loss")
    ax[1].set_title("model-selection loss")
    ax[2].set_title("mean gradient norm per epoch")
    ax[2].set_yscale("log")
    ax[1].legend(fontsize=7)
    for a in ax:
        a.set_xlabel("epoch")
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"training_{ds}.png"), dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None, sys.argv[2] if len(sys.argv) > 2 else "diagnostics")
