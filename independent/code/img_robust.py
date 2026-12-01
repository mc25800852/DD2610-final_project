"""ImageNet explanation robustness, reduced version (paper-only track). Protocol: SPEC_IMG_r0.md.

DenseNet121, zero baseline, Captum LIME / KernelSHAP / Feature Ablation, uncalibrated vs ReCalX.
torchvision, captum and scikit-image are imported only where needed, so the pure parts can be tested without them.
"""
import glob
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time

import numpy as np
import pandas as pd
import torch

import recalx_core as rc

CFG = {
    "stage": "pilot",
    "model": "densenet121", "weights": "IMAGENET1K_V1",
    "data_root": "/kaggle/input",                       # searched for the validation folder and label files
    "val_dir": None, "labels_csv": None, "synset_file": None,
    "split_seed": 20261129, "n_cal": 200, "n_eval": 200, "n_pilot": 5,
    "M": 5, "B": 10, "cal_mask_seed": 11,
    "n_segments": 200,
    "n_noise": 50, "noise": 0.1, "noise_seed": 22,
    "expl_seed": 33, "methods": ["lime", "kernelshap", "ablation"],
    "seed_modes": ["shared", "independent"],            # 3a uses ["shared"]
    "floor_repeat": True,                               # pilot: phi(x) again with another seed
    "deterministic_methods": [],                        # not recomputed for further seed modes
    "forward_batch": 128, "perturbations_per_eval": 64,
    "min_clean_acc": 0.65,
    "expected_temps": None,                             # 3a: must reproduce the pilot temperatures (r1, R5)
    "resume_from": None,                                # folder with images/*.npz from an interrupted run
}
# r2: 3a adds independent seeds as a secondary condition; ablation has no randomness, so it is not recomputed there
STAGE_DEFAULTS = {"pilot": {}, "3a": {"seed_modes": ["shared", "independent"], "deterministic_methods": ["ablation"],
                                      "floor_repeat": True}}
PREDICTORS = ("uncalibrated", "recalx")
PRIMARY = "V5_quantus_pixels"                                       # frozen in SPEC_IMG r1
# Table 3, DenseNet121, zero baseline: (uncalibrated, ReCalX)
TABLE3 = {("S_AVG", "lime"): (1.174, 0.952), ("S_AVG", "kernelshap"): (1.465, 1.125), ("S_AVG", "ablation"): (0.716, 0.602),
          ("S_MAX", "lime"): (1.649, 1.101), ("S_MAX", "kernelshap"): (2.649, 1.535), ("S_MAX", "ablation"): (0.777, 0.776)}


def check(name, ok, detail=""):
    return {"check": name, "passed": bool(ok), "detail": str(detail)}


# ----------------------------------------------------------------------------- data
def find_imagenet(cfg):
    root = cfg["data_root"]

    def search(*tail):          # fixed depths only: a recursive search would walk the 1.3 million training images
        for depth in range(4):
            hits = sorted(glob.glob(os.path.join(root, *(["*"] * depth), *tail)))
            if hits:
                return hits[0]
        return None

    val = cfg["val_dir"] or search("ILSVRC", "Data", "CLS-LOC", "val")
    lab = cfg["labels_csv"] or search("LOC_val_solution.csv")
    syn = cfg["synset_file"] or search("LOC_synset_mapping.txt")
    if not (val and lab and syn):
        raise FileNotFoundError(f"ImageNet validation data not found under {root} (val={val}, labels={lab}, synsets={syn}). "
                                "Add the competition data 'imagenet-object-localization-challenge' or set the three paths.")
    return val, lab, syn


def load_index(val_dir, labels_csv, synset_file):
    wnids = sorted(line.split()[0] for line in open(synset_file, encoding="utf-8") if line.strip())
    cls = {w: i for i, w in enumerate(wnids)}                      # torchvision class order = sorted wnids
    df = pd.read_csv(labels_csv)
    ids = df["ImageId"].astype(str).to_numpy()
    y = np.array([cls[s.split()[0]] for s in df["PredictionString"].astype(str)])
    order = np.argsort(ids)
    return ids[order], y[order], len(wnids)


def split_images(n, cfg):
    perm = np.random.default_rng(cfg["split_seed"]).permutation(n)
    a, b, c = cfg["n_cal"], cfg["n_cal"] + cfg["n_eval"], cfg["n_cal"] + cfg["n_eval"] + cfg["n_pilot"]
    return {"cal": perm[:a], "eval": perm[a:b], "pilot": perm[b:c]}


# ----------------------------------------------------------------------------- severity and perturbations
def perturbed_count(x, x_cur, seg_flat, d):
    """Number of segments in which any pixel/channel of each batch element differs from the current input."""
    n = x.shape[0]
    changed = (x != x_cur).any(dim=1).reshape(n, -1).float()
    per_seg = torch.zeros(n, d, device=x.device).scatter_add_(1, seg_flat.expand(n, -1), changed)
    return (per_seg > 0).sum(dim=1)


def calibration_masks(d, cfg, rng):
    """(B*M, d) keep masks and their bins for one image (I6)."""
    keep, bins = [], []
    for b in range(cfg["B"]):
        if len(rc.counts_for_bin(b, d, cfg["B"])) == 0:
            continue
        keep.append(rc.sample_masks(cfg["M"], d, b, cfg["B"], rng)[0])   # (keep mask, counts)
        bins += [b] * cfg["M"]
    return np.concatenate(keep), np.array(bins)


def apply_segment_masks(x, seg, keep):
    """x: (1,C,H,W); seg: (H,W) long; keep: (n,d) bool. Removed segments are set to 0 (I2)."""
    k = torch.as_tensor(keep, device=x.device)
    pixel_keep = k[:, seg.reshape(-1)].reshape(len(k), 1, *seg.shape)
    return torch.where(pixel_keep, x.expand(len(k), -1, -1, -1), torch.zeros((), device=x.device))


@torch.no_grad()
def logits_of(model, x, batch):
    return torch.cat([model(x[i:i + batch]).float() for i in range(0, len(x), batch)])


def calibrate(model, images, labels, cfg, device):
    """images: iterable of (x (1,C,H,W), seg (H,W)). Returns temperatures and diagnostics."""
    all_l, all_y, all_b, clean_ok = [], [], [], []
    rng = np.random.default_rng(cfg["cal_mask_seed"])
    for (x, seg), y in zip(images, labels):
        x, seg = x.to(device), seg.to(device)
        d = int(seg.max()) + 1
        keep, bins = calibration_masks(d, cfg, rng)
        xp = apply_segment_masks(x, seg, keep)
        got = perturbed_count(xp, x, seg.reshape(1, -1), d).cpu().numpy()
        assert np.array_equal(rc.bin_of_count(got, d, cfg["B"]), bins), "calibration severity mismatch"
        all_l.append(logits_of(model, xp, cfg["forward_batch"]).double().cpu().numpy())
        clean_ok.append(int(logits_of(model, x, 1).argmax(1).item()) == int(y))
        all_y.append(np.full(len(bins), y))
        all_b.append(bins)
    L, Y, Bn = np.concatenate(all_l), np.concatenate(all_y), np.concatenate(all_b)
    temps, rows = np.ones(cfg["B"]), []
    for b in range(cfg["B"]):
        m = Bn == b
        if not m.any():
            continue
        T, info = rc.fit_temperature(L[m], Y[m])
        temps[b] = T
        p1, pT = rc.softmax_T(L[m], np.ones(m.sum())), rc.softmax_T(L[m], np.full(m.sum(), T))
        rows.append({"bin": b, "T": T, "n": int(m.sum()), "nll_uncal": rc.nll(p1, Y[m]), "nll_recalx": rc.nll(pT, Y[m]),
                     "argmax_unchanged": bool((p1.argmax(1) == pT.argmax(1)).all())})
    return temps, float(np.mean(clean_ok)), rows


# ----------------------------------------------------------------------------- explained function
class Explained:
    """Forward function handed to Captum. Records logits for the first predictor and replays them for the second
    (identical seeds give identical perturbed inputs; checksums are compared)."""

    def __init__(self, model, seg, x_cur, B):
        self.model, self.x_cur, self.B = model, x_cur, B
        self.seg_flat = seg.reshape(1, -1)
        self.d = int(seg.max()) + 1
        self.store, self.mode, self.i, self.temps, self.mismatch, self.n_forward = [], "record", 0, None, 0, 0

    def record(self, temps):
        self.store, self.mode, self.i, self.temps = [], "record", 0, temps

    def replay(self, temps):
        self.mode, self.i, self.temps = "replay", 0, temps

    @torch.no_grad()
    def __call__(self, x):
        key = (tuple(x.shape), float(x.double().sum()), float(x.double().abs().sum()))
        if self.mode == "record":
            logits = self.model(x).float()
            self.n_forward += len(x)
            self.store.append((key, logits))
        else:
            ok = self.i < len(self.store) and self.store[self.i][0][0] == key[0] and \
                all(math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-6) for a, b in zip(self.store[self.i][0][1:], key[1:]))
            if ok:
                logits = self.store[self.i][1]
            else:                                   # counted and reported as a blocking failure
                self.mismatch += 1
                logits = self.model(x).float()
        self.i += 1
        k = perturbed_count(x, self.x_cur, self.seg_flat, self.d).cpu().numpy()
        T = torch.as_tensor(self.temps[rc.bin_of_count(k, self.d, self.B)], device=x.device, dtype=logits.dtype)
        return torch.softmax(logits / T[:, None], dim=1)


def captum_explain(method, fn, x, seg, target, cfg):
    from captum.attr import FeatureAblation, KernelShap, Lime
    cls = {"lime": Lime, "kernelshap": KernelShap, "ablation": FeatureAblation}[method]
    mask = seg.reshape(1, 1, *seg.shape)
    with torch.no_grad():                           # defaults everywhere except the batching argument (I9)
        return cls(fn).attribute(x, target=target, feature_mask=mask,
                                 perturbations_per_eval=cfg["perturbations_per_eval"])


def per_segment(attr, seg, d):
    """Pixel attributions -> one value per segment, plus the largest within-segment spread (should be ~0)."""
    a = attr[0].double().reshape(attr.shape[1], -1)
    s = seg.reshape(-1)
    cnt = torch.bincount(s, minlength=d).double()
    mean = torch.zeros(d, dtype=torch.float64, device=a.device).scatter_add_(0, s, a.mean(0)) / cnt
    return mean, float((a - mean[s][None, :]).abs().max())


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)


def expl_seed(cfg, image_pos, method, j):
    h = hashlib.sha256(f"{cfg['expl_seed']}|{image_pos}|{method}|{j}".encode()).hexdigest()
    return int(h[:8], 16)


def noise_for(cfg, image_pos, shape, device):
    g = torch.Generator().manual_seed(cfg["noise_seed"] * 100003 + int(image_pos))
    e = (torch.rand((cfg["n_noise"], *shape[1:]), generator=g) * 2 - 1) * cfg["noise"]
    return e.to(device)


def explain_image(model, x, seg, temps, image_pos, cfg, explainer=captum_explain):
    """All explanations for one image. phi arrays have shape (n_noise + 1, d); row 0 is the clean x."""
    d = int(seg.max()) + 1
    device = x.device
    target = int(logits_of(model, x, 1).argmax(1).item())           # I8: fixed from the clean, uncalibrated prediction
    eps = noise_for(cfg, image_pos, x.shape, device)
    xs = [x] + [x + eps[j:j + 1] for j in range(cfg["n_noise"])]
    preds = np.array([int(logits_of(model, xi, 1).argmax(1).item()) for xi in xs])
    out = {"d": d, "target": target, "preds": preds, "pixels": torch.bincount(seg.reshape(-1), minlength=d).cpu().numpy()}
    t_method, mismatch, spread = {}, 0, 0.0
    T = {"uncalibrated": np.ones(cfg["B"]), "recalx": temps}
    for method in cfg["methods"]:
        t0 = time.perf_counter()
        for mode in cfg["seed_modes"]:
            first = cfg["seed_modes"][0]
            if mode != first and method in cfg["deterministic_methods"]:
                for p in PREDICTORS:
                    out[f"phi_{mode}_{method}_{p}"] = out[f"phi_{first}_{method}_{p}"]
                continue
            phi = {p: np.zeros((len(xs), d)) for p in PREDICTORS}
            for j, xi in enumerate(xs):
                fn = Explained(model, seg, xi, cfg["B"])
                seed = expl_seed(cfg, image_pos, method, j if mode == "independent" else 0)
                for pi, p in enumerate(PREDICTORS):
                    (fn.record if pi == 0 else fn.replay)(T[p])
                    seed_all(seed)
                    v, s = per_segment(explainer(method, fn, xi, seg, target, cfg), seg, d)
                    phi[p][j] = v.cpu().numpy()
                    spread = max(spread, s)
                mismatch += fn.mismatch
            for p in PREDICTORS:
                out[f"phi_{mode}_{method}_{p}"] = phi[p].astype(np.float32)
        if cfg["floor_repeat"]:                                     # same x, another seed
            fn = Explained(model, seg, x, cfg["B"])
            seed = expl_seed(cfg, image_pos, method, -1)
            for pi, p in enumerate(PREDICTORS):
                (fn.record if pi == 0 else fn.replay)(T[p])
                seed_all(seed)
                out[f"floor_{method}_{p}"] = per_segment(explainer(method, fn, x, seg, target, cfg), seg, d)[0].cpu().numpy()
            mismatch += fn.mismatch
        t_method[method] = time.perf_counter() - t0
    return out, t_method, mismatch, spread


# ----------------------------------------------------------------------------- metrics (all variants; SPEC)
def variants(phi, pixels, channels=3):
    """phi (1 + n_noise, d) -> dict variant -> array over noise draws."""
    diff = phi[1:] - phi[0]
    v1 = (diff ** 2).sum(1)
    v2 = channels * (diff ** 2 * pixels).sum(1)
    ref = (phi[0] ** 2).sum()
    ref = ref if ref > 0 else np.nan
    ref_pix = channels * (phi[0] ** 2 * pixels).sum()
    ref_pix = ref_pix if ref_pix > 0 else np.nan
    return {"V1_sq_segments": v1, "V2_sq_pixels": v2, "V3_sq_relative": v1 / ref, "V4_norm_relative": np.sqrt(v1 / ref),
            PRIMARY: np.sqrt(v2 / ref_pix)}                      # r1: the Quantus definition on pixel attributions


def metrics(out_dir, cfg):
    rows = []
    for f in sorted(glob.glob(os.path.join(out_dir, "images", "*.npz"))):
        z = np.load(f)
        d_pix = z["pixels"].astype(np.float64)
        for method in cfg["methods"]:
            for p in PREDICTORS:
                for mode in cfg["seed_modes"]:
                    for name, v in variants(z[f"phi_{mode}_{method}_{p}"].astype(np.float64), d_pix).items():
                        rows.append({"image": os.path.basename(f)[:-4], "method": method, "predictor": p, "mode": mode,
                                     "variant": name, "S_AVG": v.mean(), "S_MAX": v.max()})
                if cfg["floor_repeat"] and f"floor_{method}_{p}" in z.files:
                    base = z[f"phi_{cfg['seed_modes'][0]}_{method}_{p}"][0].astype(np.float64)
                    pair = np.stack([base, z[f"floor_{method}_{p}"]])
                    for name, v in variants(pair, d_pix).items():
                        rows.append({"image": os.path.basename(f)[:-4], "method": method, "predictor": p,
                                     "mode": "floor_repeat", "variant": name, "S_AVG": v.mean(), "S_MAX": v.max()})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "metrics_per_image.csv"), index=False)
    summ = df.groupby(["variant", "mode", "method", "predictor"])[["S_AVG", "S_MAX"]].mean().reset_index()
    summ.to_csv(os.path.join(out_dir, "metrics_summary.csv"), index=False)
    pairs = []
    wide = df.pivot_table(index=["variant", "mode", "method", "image"], columns="predictor", values=["S_AVG", "S_MAX"])
    for key, g in wide.groupby(level=[0, 1, 2]):
        for stat in ("S_AVG", "S_MAX"):
            diff = g[(stat, "recalx")] - g[(stat, "uncalibrated")]
            pairs.append({"variant": key[0], "mode": key[1], "method": key[2], "stat": stat, "n_images": len(diff),
                          "mean_recalx_minus_uncal": diff.mean(), "share_images_recalx_lower": (diff < 0).mean()})
    pd.DataFrame(pairs).to_csv(os.path.join(out_dir, "metrics_paired.csv"), index=False)
    return df, summ, pd.DataFrame(pairs)


def table3_compare(out_dir, df, paired):
    """Primary variant next to Table 3, for the primary (shared) and secondary (independent) seed modes; paired
    difference with a bootstrap interval over images, and the repeat-seed noise floor."""
    rows = []
    d = df[df.variant == PRIMARY]
    for mode in ("shared", "independent"):
        for (stat, method), (pu, px) in TABLE3.items():
            g = d[(d["mode"] == mode) & (d.method == method)].pivot(index="image", columns="predictor", values=stat)
            if g.empty:
                continue
            diff = g.recalx - g.uncalibrated
            boot = np.random.default_rng(1).choice(diff.to_numpy(), (2000, len(diff))).mean(1)
            fl = d[(d["mode"] == "floor_repeat") & (d.method == method)].groupby("predictor")[stat].mean()
            rows.append({"seed_mode": mode, "role": "primary" if mode == "shared" else "secondary", "stat": stat,
                         "method": method, "n_images": len(diff), "uncalibrated": g.uncalibrated.mean(),
                         "recalx": g.recalx.mean(), "paper_uncalibrated": pu, "paper_recalx": px, "diff": diff.mean(),
                         "diff_boot_p2.5": np.quantile(boot, 0.025), "diff_boot_p97.5": np.quantile(boot, 0.975),
                         "paper_diff": px - pu, "share_images_recalx_lower": (diff < 0).mean(),
                         "floor_uncalibrated": fl.get("uncalibrated", np.nan), "floor_recalx": fl.get("recalx", np.nan)})
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(out_dir, "table3_comparison.csv"), index=False)
    return t


# ----------------------------------------------------------------------------- Kaggle run
def load_model(cfg, device):
    import torchvision
    w = torchvision.models.DenseNet121_Weights[cfg["weights"]]
    m = torchvision.models.densenet121(weights=w).eval().to(device)
    for q in m.parameters():
        q.requires_grad_(False)
    return m, w.transforms()


def make_loader(val_dir, ids, tf, cfg):
    """Returns f(position) -> (x (1,3,224,224), seg (224,224) long) using the weights' own preprocessing."""
    from PIL import Image
    from skimage.segmentation import slic
    mean = torch.tensor(tf.mean).view(3, 1, 1)
    std = torch.tensor(tf.std).view(3, 1, 1)

    def load(pos):
        im = Image.open(os.path.join(val_dir, ids[pos] + ".JPEG")).convert("RGB")
        x = tf(im)
        rgb = (x * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
        seg = slic(rgb, n_segments=cfg["n_segments"], start_label=0)
        _, seg = np.unique(seg, return_inverse=True)                # consecutive labels 0..d-1
        return x[None], torch.from_numpy(seg.reshape(rgb.shape[:2]).astype(np.int64))

    return load


def sanity_checks(model, load, pos, temps, cfg, device, explainer=captum_explain):
    """Constructed-perturbation severity check and one ablation value recomputed by hand."""
    x, seg = load(pos)
    x, seg = x.to(device), seg.to(device)
    d = int(seg.max()) + 1
    rows = []
    for k in (0, 1, d // 2, d):
        keep = np.ones((1, d), bool)
        keep[0, :k] = False
        got = int(perturbed_count(apply_segment_masks(x, seg, keep), x, seg.reshape(1, -1), d)[0])
        rows.append(check(f"severity count for {k} removed segments", got == k, f"{got}"))
    target = int(logits_of(model, x, 1).argmax(1).item())
    fn = Explained(model, seg, x, cfg["B"])
    fn.record(temps)
    v, _ = per_segment(explainer("ablation", fn, x, seg, target, cfg), seg, d)
    keep = np.ones((1, d), bool)
    keep[0, 0] = False
    l0 = logits_of(model, x, 1)
    l1 = logits_of(model, apply_segment_masks(x, seg, keep), 1)
    p0 = torch.softmax(l0 / float(temps[0]), 1)[0, target]
    p1 = torch.softmax(l1 / float(temps[rc.bin_of_count(1, d, cfg["B"])]), 1)[0, target]
    err = abs(float(p0 - p1) - float(v[0]))
    rows.append(check("ablation value of segment 0 recomputed by hand (tol 1e-4)", err < 1e-4, f"{err:.2e}"))
    return rows


def throughput(model, cfg, device, shape):
    """Forward images per second (float32, and fp16 autocast on a GPU). Informational; explanations run in float32."""
    out = {}
    x = torch.randn(cfg["forward_batch"], *shape, device=device)
    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    for name, amp in (("float32", False), ("amp_fp16", True)):
        if amp and device != "cuda":
            continue
        with torch.no_grad(), torch.autocast(device, enabled=amp):
            model(x)
            sync()
            t = time.perf_counter()
            for _ in range(8):
                model(x)
            sync()
        out[name + "_img_per_s"] = 8 * len(x) / (time.perf_counter() - t)
    return out


def run(cfg=None, out_dir="img_out", model_and_loader=None, explainer=captum_explain, index=None):
    cfg = {**CFG, **STAGE_DEFAULTS.get((cfg or {}).get("stage", CFG["stage"]), {}), **(cfg or {})}
    os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t_all = time.perf_counter()
    checks = []
    if model_and_loader is None:
        val, lab, syn = find_imagenet(cfg)
        ids, y, n_classes = load_index(val, lab, syn)
        checks.append(check("1000 classes and 50,000 labelled images", n_classes == 1000 and len(ids) == 50000,
                            f"{n_classes}, {len(ids)}"))
        model, tf = load_model(cfg, device)
        load = make_loader(val, ids, tf, cfg)
    else:                                                             # tests: injected model, loader and index
        model, load = model_and_loader
        ids, y = index
    sp = split_images(len(ids), cfg)
    sets = [set(sp[k].tolist()) for k in ("cal", "eval", "pilot")]
    checks.append(check("calibration, evaluation and pilot images disjoint",
                        sum(map(len, sets)) == len(set().union(*sets))))
    json.dump({k: [str(ids[i]) for i in v] for k, v in sp.items()}, open(os.path.join(out_dir, "image_split.json"), "w"))

    t = time.perf_counter()
    temps, acc, cal_rows = calibrate(model, (load(i) for i in sp["cal"]), y[sp["cal"]], cfg, device)
    t_cal = time.perf_counter() - t
    pd.DataFrame(cal_rows).to_csv(os.path.join(out_dir, "calibration.csv"), index=False)
    checks.append(check(f"clean accuracy on calibration images > {cfg['min_clean_acc']}", acc > cfg["min_clean_acc"], f"{acc:.3f}"))
    checks.append(check("temperatures finite and positive", np.all(np.isfinite(temps)) and np.all(temps > 0), temps.round(4)))
    checks.append(check("argmax unchanged by temperature", all(r["argmax_unchanged"] for r in cal_rows)))
    print(f"[calibration] {t_cal:.0f}s  clean acc {acc:.3f}\n" + pd.DataFrame(cal_rows).round(4).to_string(index=False), flush=True)

    which = "pilot" if cfg["stage"] == "pilot" else "eval"
    images = sp[which]
    checks += sanity_checks(model, load, int(images[0]), temps, cfg, device, explainer)

    def save_checks():
        pd.DataFrame(checks).to_csv(os.path.join(out_dir, "checks.csv"), index=False)
        bad = [c for c in checks if not c["passed"]]
        if bad:
            raise RuntimeError("blocking check failed: " + "; ".join(f"{c['check']} ({c['detail']})" for c in bad))

    if cfg["expected_temps"] is not None:
        ref = np.asarray(cfg["expected_temps"])
        rel = float(np.abs(temps / ref - 1).max())
        checks.append(check("temperatures reproduce the pilot (rel < 1e-3)", rel < 1e-3, f"{rel:.2e}"))
    save_checks()
    if cfg["resume_from"]:
        for f in glob.glob(os.path.join(cfg["resume_from"], "images", "*.npz")):
            if not f.endswith(".tmp.npz"):
                shutil.copy(f, os.path.join(out_dir, "images"))
    speed = {}
    if cfg["stage"] == "pilot":
        speed = throughput(model, cfg, device, load(int(images[0]))[0].shape[1:])
    timing, mism, spread = [], 0, 0.0
    for n, pos in enumerate(images):
        f = os.path.join(out_dir, "images", f"{ids[pos]}.npz")
        if os.path.exists(f):
            continue                                                  # resume
        x, seg = load(int(pos))
        out, tm, m, s = explain_image(model, x.to(device), seg.to(device), temps, int(pos), cfg, explainer)
        mism, spread = mism + m, max(spread, s)
        np.savez_compressed(f + ".tmp.npz", **out)
        os.replace(f + ".tmp.npz", f)
        timing.append({"image": str(ids[pos]), "d": out["d"], "class_change_share": float((out["preds"][1:] != out["target"]).mean()),
                       **{f"seconds_{k}": v for k, v in tm.items()}})
        pd.DataFrame(timing).to_csv(os.path.join(out_dir, "timing_per_image.csv"), index=False)
        print(f"[{which}] {n + 1}/{len(images)} d={out['d']} " + " ".join(f"{k}={v:.1f}s" for k, v in tm.items()), flush=True)
    checks.append(check("replayed inputs identical to recorded inputs", mism == 0, f"{mism} mismatches"))
    checks.append(check("attributions constant within a segment (tol 1e-6)", spread < 1e-6, f"{spread:.2e}"))
    save_checks()
    n_files = len([f for f in glob.glob(os.path.join(out_dir, "images", "*.npz")) if not f.endswith(".tmp.npz")])
    checks.append(check("one result file for every image of the stage", n_files == len(images), f"{n_files} / {len(images)}"))
    save_checks()
    df, summ, paired = metrics(out_dir, cfg)
    table3_compare(out_dir, df, paired)
    info = {"config": cfg, "temps": temps.tolist(), "clean_acc_cal": acc, "calibration_seconds": t_cal,
            "throughput": speed, "total_seconds": time.perf_counter() - t_all,
            "env": {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__,
                    "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None},
            "code_sha256_lf": {m: hashlib.sha256(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), m), "rb")
                                                 .read().replace(b"\r\n", b"\n")).hexdigest()
                               for m in ("recalx_core.py", "img_robust.py")}}
    try:
        from importlib.metadata import version
        info["env"]["quantus"] = version("quantus")
    except Exception:
        info["env"]["quantus"] = None
    for mod in ("captum", "skimage", "torchvision", "sklearn"):
        if mod in sys.modules:
            info["env"][mod] = getattr(sys.modules[mod], "__version__", "?")
    if timing and cfg["stage"] == "pilot":
        t = pd.DataFrame(timing)
        per_image = float(t[[c for c in t if c.startswith("seconds_")]].sum(axis=1).mean())
        # 3a runs the shared mode plus the floor repeat: about (51 + 1) of the (2 * 51 + 1) explanation rounds timed here
        frac = (cfg["n_noise"] + 2) / (len(cfg["seed_modes"]) * (cfg["n_noise"] + 1) + 1)
        info["projected_hours_3a"] = per_image * frac * cfg["n_eval"] / 3600
        print(f"[pilot] {per_image:.0f}s per image here; projected 3a ({cfg['n_eval']} images, shared seeds): "
              f"{info['projected_hours_3a']:.2f} h")
    json.dump(info, open(os.path.join(out_dir, "run_info.json"), "w"), indent=1, default=str)
    print(f"[done] checks failed: 0 / {len(checks)}; total {(time.perf_counter() - t_all) / 60:.1f} min")
    return {"summary": summ, "paired": paired, "info": info, "checks": checks}


# ----------------------------------------------------------------------------- library information (read, not executed)
def library_info(out_path="library_info.txt"):
    """Signatures of the Captum / scikit-image calls used, and the installed Quantus sensitivity source."""
    import importlib.util
    import inspect
    lines = []
    try:
        from captum.attr import FeatureAblation, KernelShap, Lime
        for c in (Lime, KernelShap, FeatureAblation):
            lines += [f"== captum {c.__name__}.__init__{inspect.signature(c.__init__)}",
                      f"== captum {c.__name__}.attribute{inspect.signature(c.attribute)}"]
        lines += ["== captum Lime.__init__ source", inspect.getsource(Lime.__init__)]
        import captum
        lines.append(f"captum version {captum.__version__}")
    except Exception as e:  # recorded, not hidden
        lines.append(f"captum: {type(e).__name__}: {e}")
    try:
        import skimage
        from skimage.segmentation import slic
        lines += [f"== skimage {skimage.__version__} slic{inspect.signature(slic)}"]
    except Exception as e:
        lines.append(f"skimage: {type(e).__name__}: {e}")
    spec = importlib.util.find_spec("quantus")
    if spec is None:
        lines.append("quantus: NOT INSTALLED")
    else:
        root = os.path.dirname(spec.origin)
        for name in ("avg_sensitivity.py", "max_sensitivity.py"):
            for p in glob.glob(os.path.join(root, "**", name), recursive=True):
                lines += [f"===== quantus file {os.path.relpath(p, root)}", open(p, encoding="utf-8").read()]
        for pattern in ("norm_func.py", "perturb_func.py"):
            for p in glob.glob(os.path.join(root, "functions", pattern)):
                lines += [f"===== quantus file {os.path.relpath(p, root)}", open(p, encoding="utf-8").read()]
    open(out_path, "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines[:12]))
    print(f"... full text in {out_path}")
