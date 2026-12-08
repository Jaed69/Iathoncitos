"""E15: cheap levers on the current recipe, each judged inside the blend (jun1, jun2).

Lines (run: python -m train.experiments.e15_levers <line> [...]; log to cache/e15.log):
- post:     temporal smoothing of the blend along the hours of a day, and per-variable ridge/nets weights.
- capacity: replacement of the local5 / local9 members by wider or longer nets (cache t3_*).
- recency:  fine-tune of the nets on the newest weeks, and a recency-weighted wind ridge.
A change is judged with data.paired_bootstrap on the scored hours of one fold, with any weight chosen on
the other fold.
"""
import os
import sys

import time

import numpy as np
import torch

from downscaling import data, ensemble, pipeline

from . import cv, variants

PRED = os.path.join(cv.CACHE, "preds")
FOLDS = ("jun1", "jun2")
RW = np.asarray(ensemble.RIDGE_WEIGHT, np.float32)


def load_fold(d, fold):
    """Validation truth, climatology and the cached parts of the current recipe."""
    t = d["ttr"]
    fit, val = next((f, v) for n, f, v in data.folds(t) if n == fold)
    ld = lambda n: np.load(os.path.join(PRED, f"{n}_s0_{fold}.npy"), mmap_mode="r")
    blend, ridge = ld("recipe"), ld("ridgeuv")
    h = data.hour(t[val])
    nets = (blend - RW * ridge) / (1 - RW)                  # invert the blend (hour 00 is the ridge)
    nets[h == 0] = ridge[h == 0]
    return dict(y=d["Ytr"][val], t=t[val], clim=data.climatology(d["Ytr"][fit], t[fit]),
                blend=blend, ridge=ridge, nets=nets, fold=fold)


def gain(S, new, base=None):
    """Paired bootstrap of new - base on the fold S; base defaults to the recipe blend."""
    return data.paired_bootstrap(new, S["blend"] if base is None else base, S["y"], S["t"], S["clim"])


def fmt(r):
    return f"{r['delta']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] P {r['p_better']:.2f}"


def smooth(p, t, kernel):
    """Smooth along the hours of each UTC day with `kernel` (odd length); hour 00 is never used or changed.

    Frames outside 01-23 of the same day are skipped and the kernel renormalised, so no value crosses 00 UTC.
    Missing hours (not in t) are skipped as well.
    """
    h, day = data.hour(t), np.array([k[:8] for k in t])
    r = len(kernel) // 2
    out = p.copy()
    index = {(d_, h_): i for i, (d_, h_) in enumerate(zip(day, h))}
    for i in np.where(h != 0)[0]:
        idx, w = [], []
        for o in range(-r, r + 1):
            j = index.get((day[i], h[i] + o))
            if j is not None and h[i] + o != 0:
                idx.append(j)
                w.append(kernel[o + r])
        out[i] = np.tensordot(np.asarray(w, np.float32) / sum(w), p[idx], 1)
    return out


def line_post(d):
    S = {f: load_fold(d, f) for f in FOLDS}
    keep = lambda s: data.hour(s["t"]) % 3 == 0
    for f, s in S.items():
        print(f"{f}: blend {data.score(s['blend'], s['y'], s['t'], s['clim'])[0]:.4f} "
              f"ridge {data.score(s['ridge'], s['y'], s['t'], s['clim'])[0]:.4f} nets {data.score(s['nets'], s['y'], s['t'], s['clim'])[0]:.4f}")
    print("1a. temporal smoothing of the blend (all variables), delta vs recipe:")
    for name, k in (("[.25 .5 .25]", [.25, .5, .25]), ("[.15 .7 .15]", [.15, .7, .15]), ("[1 2 3 2 1]/9", [1, 2, 3, 2, 1])):
        print(f"  {name:14s}", " | ".join(f"{f} {fmt(gain(s, smooth(s['blend'], s['t'], k)))}" for f, s in S.items()), flush=True)
    print("1a'. smoothing the nets only (before the blend), [.25 .5 .25]:")
    print("  ", " | ".join(f"{f} {fmt(gain(s, RW * s['ridge'] + (1 - RW) * smooth(s['nets'], s['t'], [.25, .5, .25])))}" for f, s in S.items()))
    print("1a''. smoothing per variable, [.25 .5 .25] on one variable only:")
    for v, vn in enumerate(("RH", "T", "U", "V")):
        res = []
        for f, s in S.items():
            new = s["blend"].copy()
            new[..., v] = smooth(s["blend"], s["t"], [.25, .5, .25])[..., v]
            res.append(f"{f} {fmt(gain(s, new))}")
        print(f"  {vn}:", " | ".join(res), flush=True)
    print("1b. per-variable ridge weight (grid 0..1), chosen on one fold, applied to the other:")
    grid = np.linspace(0, 1, 21)
    ratio = lambda p, s: data.score(p, s["y"], s["t"], s["clim"])[1] / data.score(p, s["y"], s["t"], s["clim"])[2]
    best = {f: grid[np.array([ratio(g * s["ridge"] + (1 - g) * s["nets"], s) for g in grid]).argmin(0)] for f, s in S.items()}
    mean = grid[np.array([sum(ratio(g * s["ridge"] + (1 - g) * s["nets"], s) for s in S.values()) for g in grid]).argmin(0)]
    print(f"  best weight per variable on jun1 {best['jun1']}, jun2 {best['jun2']}, 2-fold mean {mean}, current {RW}")
    for a, b in (("jun1", "jun2"), ("jun2", "jun1")):
        w = best[a]
        s = S[b]
        print(f"  weights from {a} -> {b}: {fmt(gain(s, w * s['ridge'] + (1 - w) * s['nets']))}")
    print("  2-fold mean weights (in sample) ->", " | ".join(
        f"{f} {fmt(gain(s, mean * s['ridge'] + (1 - mean) * s['nets']))}" for f, s in S.items()), flush=True)


def line_smooth(d):
    """Strength sweep of the 3-tap kernel [a, 1-2a, a], all variables and without T."""
    S = {f: load_fold(d, f) for f in FOLDS}
    print("1c. kernel strength a, all variables / RH,U,V only:")
    for a in (0.05, 0.1, 0.15, 0.2):
        sm = {f: smooth(s["blend"], s["t"], [a, 1 - 2 * a, a]) for f, s in S.items()}
        rhuv = {}
        for f, s in S.items():
            new = s["blend"].copy()
            new[..., [0, 2, 3]] = sm[f][..., [0, 2, 3]]
            rhuv[f] = new
        print(f"  a={a:.2f} all:", " | ".join(f"{f} {fmt(gain(s, sm[f]))}" for f, s in S.items()))
        print(f"  a={a:.2f} RH,U,V:", " | ".join(f"{f} {fmt(gain(s, rhuv[f]))}" for f, s in S.items()), flush=True)


L5, L9 = ensemble.L5, ensemble.L9
# name -> (base kind, Config overrides, seeds). `base5/base9` are the recipe members retrained here as reference.
CAPACITY = {
    "l5_w96": ("local", dict(lags=L5, wc=96, w=96), (0, 1)),
    "l5_e30": ("local", dict(lags=L5, epochs=30), (0, 1)),
    "l9_base": ("local", dict(lags=L9), (0, 1, 2)),
    "l9_w96": ("local", dict(lags=L9, wc=96, w=96), (0, 1)),
}
# Not run for lack of GPU time (the shared GPU makes one net-fold take ~5 min): w96 + e30 together, local9 e30.


def train_members(d, members, tag=""):
    """Fit `members` {name: (kind, overrides, seeds)} on jun1 / jun2 and cache t3_<name>_s<seed>_<fold>.npy."""
    Y, t, static = d["Ytr"], d["ttr"], d["static"]
    for name, (kind, over, seeds) in members.items():
        cfg = ensemble.member_config(over)
        inp = pipeline.build_inputs(d["Xtr"], t, cfg)
        for fold, fit, val in data.folds(t):
            if fold not in FOLDS:
                continue
            todo = [s for s in seeds if not os.path.exists(os.path.join(PRED, f"t3_{name}_s{s}_{fold}.npy"))]
            if not todo:
                continue
            inp_fit, inp_val = pipeline.subset(inp, fit), pipeline.subset(inp, val)
            bf, bv, _ = variants.bases(kind, fold, inp_fit, inp_val, Y[fit], t[fit], t[val], static, cfg)
            for seed in todo:
                t0 = time.time()
                cfg.seed = seed
                net = pipeline.fit_stage2(inp_fit, Y[fit], bf, static, cfg)
                np.save(os.path.join(PRED, f"t3_{name}_s{seed}_{fold}.npy"), pipeline.predict_stage2(net, inp_val, bv, static, cfg))
                print(f"{name} s{seed} {fold} done [{time.time() - t0:.0f}s] peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)


def swap(S, old, new, n_nets=8):
    """Nets of the recipe with the members `old` (cache names) replaced by `new`, per fold."""
    ld = lambda n, f: np.load(os.path.join(PRED, f"{n}_{f}.npy"), mmap_mode="r")
    out = {}
    for f, s in S.items():
        h = data.hour(s["t"])
        nets = s["nets"] + (sum(ld(n, f) for n in new) - sum(ld(n, f) for n in old)) / n_nets
        nets[h == 0] = s["ridge"][h == 0]
        out[f] = RW * s["ridge"] + (1 - RW) * nets
        out[f][h == 0] = s["ridge"][h == 0]
    return out


def line_capacity(d):
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.36)       # < 3 GB of the shared 8 GB GPU
    train_members(d, CAPACITY)
    S = {f: load_fold(d, f) for f in FOLDS}
    print("2. capacity / length as replacements inside the blend (paired vs the recipe blend):")
    for key in ("l5_w96", "l5_e30"):
        for sd in (0, 1):
            new = swap(S, [f"local_s{sd}"], [f"t3_{key}_s{sd}"])
            print(f"  {key} seed {sd} replaces local5:", " | ".join(f"{f} {fmt(gain(s, new[f]))}" for f, s in S.items()), flush=True)
    for key in ("l9_w96",):
        new = swap(S, [f"t3_l9_base_s{k}" for k in (0, 1)], [f"t3_{key}_s{k}" for k in (0, 1)])
        print(f"  {key} seeds 0,1 replace local9 s0,s1:", " | ".join(f"{f} {fmt(gain(s, new[f]))}" for f, s in S.items()), flush=True)


FINETUNE = {
    "l5_ftA": ("local", dict(lags=L5, ft_epochs=3, ft_lr=2e-4, ft_weeks=3.0), (0, 1)),
    "l5_ftB": ("local", dict(lags=L5, ft_epochs=4, ft_lr=1e-3, ft_weeks=3.0), (0, 1)),
}


def line_finetune(d):
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.36)
    train_members(d, FINETUNE)
    S = {f: load_fold(d, f) for f in FOLDS}
    print("3a. recency fine-tune of the local5 net, replacing it inside the blend (paired vs the recipe blend):")
    for key in FINETUNE:
        for sd in (0, 1):
            new = swap(S, [f"local_s{sd}"], [f"t3_{key}_s{sd}"])
            print(f"  {key} seed {sd}:", " | ".join(f"{f} {fmt(gain(s, new[f]))}" for f, s in S.items()), flush=True)
    print("  reference, same-recipe seed 1 instead of seed 0 (seed noise):", " | ".join(
        f"{f} {fmt(gain(s, swap(S, ['local_s0'], ['local_s1'])[f]))}" for f, s in S.items()), flush=True)


TAUS = tuple(float(a) for a in os.environ.get("E15_TAUS", "40,80,150").split(","))


def line_ridge_recency(d):
    """Recency-weighted ridges (the 4-variable ridge and the wind ridge) inside the blend."""
    from downscaling import features, linear
    X, Y, t = d["Xtr"], d["Ytr"], d["ttr"]
    W = data.windows(X, t, L5)
    Ww = data.windows(features.wind_channels(X, t), t, L5)
    S = {f: load_fold(d, f) for f in FOLDS}
    print("3b. recency-weighted ridge (tau in days) inside the blend, delta vs the recipe blend:")
    for tau in TAUS:
        res, res_uv, res_h0 = [], [], []
        for fold, fit, val in data.folds(t):
            if fold not in FOLDS:
                continue
            s, hv = S[fold], data.hour(t[val])
            wts = linear.recency_weights(t[fit], tau)
            r4 = linear.predict_ridge(linear.fit_ridge(W[fit], Y[fit], t[fit], 1e4, wts), W[val], t[val])
            ruv = linear.predict_ridge(linear.fit_ridge(Ww[fit], Y[fit][..., 2:], t[fit], ensemble.WIND_LAM, wts[:]), Ww[val], t[val])
            ridge = s["ridge"].copy()
            ridge[hv != 0, ..., :2] = r4[hv != 0, ..., :2]
            ridge[hv != 0, ..., 2:] = ruv[hv != 0]
            only_uv = s["ridge"].copy()
            only_uv[hv != 0, ..., 2:] = ruv[hv != 0]
            blend = lambda r, h0=s["ridge"]: np.where((hv == 0)[:, None, None, None], h0, RW * r + (1 - RW) * s["nets"])
            f0, v0 = fit & (data.hour(t) == 0), val & (data.hour(t) == 0)
            w0 = linear.recency_weights(t[f0], tau)
            ols = linear.fit_pixel_ols(data.interp(X[f0], d["static"]), Y[f0], w0)
            h0 = s["ridge"].copy()
            h0[hv == 0] = linear.predict_pixel_ols(ols, data.interp(X[v0], d["static"]))
            res_h0.append(f"{fold} {fmt(gain(s, blend(ridge, h0)))}")
            res.append(f"{fold} {fmt(gain(s, blend(ridge)))}")
            res_uv.append(f"{fold} {fmt(gain(s, blend(only_uv)))}")
        print(f"  tau {tau:5.0f} both ridges:", " | ".join(res))
        print(f"  tau {tau:5.0f} wind ridge only:", " | ".join(res_uv))
        print(f"  tau {tau:5.0f} both ridges + hour-00 OLS weighted:", " | ".join(res_h0), flush=True)


LINES = {"post": line_post, "smooth": line_smooth, "capacity": line_capacity, "finetune": line_finetune,
         "ridge_recency": line_ridge_recency}

if __name__ == "__main__":
    d = data.load()
    for name in sys.argv[1:]:
        LINES[name](d)
