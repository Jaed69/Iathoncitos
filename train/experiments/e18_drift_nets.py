"""E18: adapt the nets to the drift toward the dry season, judged inside the blend (jun1, jun2).

Baseline = the recipe blend whose ridges are already recency-weighted (tau 40 d, hour 00 unweighted).
Each variant retrains the local5 member and replaces local_s<seed> of the recipe nets (as e15's swap).
Variants (run: python -m train.experiments.e18_drift_nets <variant> [...]; log to cache/e18.log):
- A20 / A40: local base (climatology + per-pixel OLS) recency-weighted with tau 20 / 40 days.
- B:        base climatology from the last 30 days of the fit block only.
- C1 / C2:  fit block restricted to >= 2024-04-01 / 2024-05-01 (base as usual).
- D:        A40 base + recency-weighted net loss (Config.tau_days = 40).
Predictions are cached per seed and fold in cache/preds/t7_<variant>_s<seed>_<fold>.npy.
"""
import os
import sys
import time

import numpy as np
import torch

from downscaling import data, ensemble, features, linear, pipeline

from . import cv
from .e15_levers import FOLDS, PRED, RW, fmt, load_fold, swap

L5 = ensemble.L5
# name -> (fit-block start or None, fit_local_base kwargs, Config overrides)
VARIANTS = {
    "A20": (None, dict(tau_days=20), {}),
    "A40": (None, dict(tau_days=40), {}),
    "B": (None, dict(clim_days=30), {}),
    "C1": ("2024040100", {}, {}),
    "C2": ("2024050100", {}, {}),
    "D": (None, dict(tau_days=40), dict(tau_days=40)),
}
SEEDS = (0, 1)


def path(name, seed, fold):
    return os.path.join(PRED, f"t7_{name}_s{seed}_{fold}.npy")


def train_variant(d, name):
    start, bkw, over = VARIANTS[name]
    Y, t, static = d["Ytr"], d["ttr"], d["static"]
    cfg = ensemble.member_config(dict(lags=L5, **over))
    inp = pipeline.build_inputs(d["Xtr"], t, cfg)
    for fold, fit, val in data.folds(t):
        if fold not in FOLDS:
            continue
        todo = [s for s in SEEDS if not os.path.exists(path(name, s, fold))]
        if not todo:
            continue
        if start is not None:
            fit = fit & (t >= start)
        inp_fit, inp_val = pipeline.subset(inp, fit), pipeline.subset(inp, val)
        xf, xv = pipeline.xi_of(inp_fit, static), pipeline.xi_of(inp_val, static)
        m = linear.fit_local_base(xf, Y[fit], t[fit], **bkw)
        bf, bv = linear.predict_local_base(m, xf, t[fit]), linear.predict_local_base(m, xv, t[val])
        for seed in todo:
            t0 = time.time()
            cfg.seed = seed
            net = pipeline.fit_stage2(inp_fit, Y[fit], bf, static, cfg)
            np.save(path(name, seed, fold), pipeline.predict_stage2(net, inp_val, bv, static, cfg))
            print(f"{name} s{seed} {fold} done [{time.time() - t0:.0f}s] peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)


def recency_ridge(d, S, tau=40.0):
    """Both ridges recency-weighted (e15 line 3b), hour 00 from the unweighted ridge; cached per fold."""
    X, Y, t = d["Xtr"], d["Ytr"], d["ttr"]
    out, W, Ww = {}, None, None
    for fold, fit, val in data.folds(t):
        if fold not in FOLDS:
            continue
        p = os.path.join(PRED, f"t7_ridge{tau:g}_{fold}.npy")
        if not os.path.exists(p):
            if W is None:
                W = data.windows(X, t, L5)
                Ww = data.windows(features.wind_channels(X, t), t, L5)
            s, hv = S[fold], data.hour(t[val])
            wts = linear.recency_weights(t[fit], tau)
            r4 = linear.predict_ridge(linear.fit_ridge(W[fit], Y[fit], t[fit], 1e4, wts), W[val], t[val])
            ruv = linear.predict_ridge(linear.fit_ridge(Ww[fit], Y[fit][..., 2:], t[fit], ensemble.WIND_LAM, wts), Ww[val], t[val])
            ridge = np.array(s["ridge"])
            ridge[hv != 0, ..., :2] = r4[hv != 0, ..., :2]
            ridge[hv != 0, ..., 2:] = ruv[hv != 0]
            np.save(p, ridge)
        out[fold] = np.load(p)
    return out


def report(d, names):
    S = {f: load_fold(d, f) for f in FOLDS}
    rr = recency_ridge(d, S)
    base = {f: np.where((data.hour(s["t"]) == 0)[:, None, None, None], s["ridge"], RW * rr[f] + (1 - RW) * s["nets"]) for f, s in S.items()}
    for f, s in S.items():
        print(f"{f}: old recipe {data.score(s['blend'], s['y'], s['t'], s['clim'])[0]:.4f}, "
              f"recency-ridge baseline {data.score(base[f], s['y'], s['t'], s['clim'])[0]:.4f} "
              f"(vs old {fmt(data.paired_bootstrap(base[f], s['blend'], s['y'], s['t'], s['clim']))})")
    cmp = lambda f, new: (fmt(data.paired_bootstrap(new, base[f], S[f]["y"], S[f]["t"], S[f]["clim"])),
                          fmt(data.paired_bootstrap(new, S[f]["blend"], S[f]["y"], S[f]["t"], S[f]["clim"])))
    for name in names:
        if not all(os.path.exists(path(name, s, f)) for s in SEEDS for f in FOLDS):
            continue
        for label, old, new in (("seed 0", ["local_s0"], [f"t7_{name}_s0"]), ("seed 1", ["local_s1"], [f"t7_{name}_s1"]),
                                ("seeds 0+1", ["local_s0", "local_s1"], [f"t7_{name}_s0", f"t7_{name}_s1"])):
            rep = swap(S, old, new)                        # recipe ridge; rebuild with the recency ridge
            res, ref = [], []
            for f, s in S.items():
                h = data.hour(s["t"])
                ld = lambda n: np.load(os.path.join(PRED, f"{n}_{f}.npy"), mmap_mode="r")
                nets = s["nets"] + (sum(ld(n) for n in new) - sum(ld(n) for n in old)) / 8
                nets[h == 0] = s["ridge"][h == 0]
                blend = np.where((h == 0)[:, None, None, None], s["ridge"], RW * rr[f] + (1 - RW) * nets)
                a, b = cmp(f, blend)
                res.append(f"{f} {a}")
                ref.append(f"{f} {b}")
            print(f"  {name} {label} replaces local5, vs recency-ridge baseline:", " | ".join(res))
            print(f"  {name} {label}                 vs old recipe:", " | ".join(ref), flush=True)


if __name__ == "__main__":
    d = data.load()
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.36)
    names = [a for a in sys.argv[1:] if a in VARIANTS]
    for name in names:
        train_variant(d, name)
    report(d, names)
