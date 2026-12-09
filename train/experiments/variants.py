"""Screen U-Net variants on the two June folds and cache their validation predictions.

Run: python -m train.experiments.variants <variant> [<variant> ...]   (seeds 0 and 1 each)
Reports: mean single-seed score, 2-seed ensemble, and the 50/50 blend with the ridge base.
"""
import os
import sys
import time

import numpy as np

from downscaling import data, linear, pipeline

from . import cv

PRED = os.path.join(cv.CACHE, "preds")
SA = dict(use_base=False, epochs=20)
VARIANTS = {
    # name: (base kind, config overrides). base kind: clim | local | ridge
    "sa48": ("clim", SA),
    "sa48_noamp": ("clim", dict(SA, amp=False)),
    "sa_mix.4": ("clim", dict(SA, mixup=0.4)),
    "sa_mix1": ("clim", dict(SA, mixup=1.0)),
    "sa_mix1_e30": ("clim", dict(SA, mixup=1.0, epochs=30)),
    "sa_tau40": ("clim", dict(SA, tau_days=40)),
    "sa_tau80": ("clim", dict(SA, tau_days=80)),
    "sa_sw3": ("clim", dict(SA, scored_weight=3.0)),
    "sa_slope": ("clim", dict(SA, use_slope=True)),
    "sa_l9": ("clim", dict(SA, lags=(4, 3, 2, 1, 0, -1, -2, -3, -4))),
    "sa_l3": ("clim", dict(SA, lags=(1, 0, -1))),
    "sa_x00": ("clim", dict(SA, extra00=True)),
    "sa_noise.1": ("clim", dict(SA, noise=0.1)),
    "sa_drop.2": ("clim", dict(SA, drop=0.2)),
    "sa_wd.1": ("clim", dict(SA, wd=0.1)),
    "sa_w32": ("clim", dict(SA, w=32, wc=32)),
    "sa_w96": ("clim", dict(SA, w=96, wc=96)),
    "sa_e30": ("clim", dict(SA, epochs=30)),
    "sa_e12": ("clim", dict(SA, epochs=12)),
    "sa_lr1e-3": ("clim", dict(SA, lr=1e-3)),
    "sa_bs64": ("clim", dict(SA, bs=64)),
    "sa_pix": ("clim", dict(SA, out_scale="pixel")),
    "sa_pixh": ("clim", dict(SA, out_scale="pixel_hour")),
    "local_pix": ("local", dict(use_base=True, epochs=20, out_scale="pixel")),
    "local_pixh": ("local", dict(use_base=True, epochs=20, out_scale="pixel_hour")),
    "local_l9": ("local", dict(use_base=True, epochs=20, lags=(4, 3, 2, 1, 0, -1, -2, -3, -4))),
    "local": ("local", dict(use_base=True, epochs=20)),
    "local_mix1": ("local", dict(use_base=True, epochs=20, mixup=1.0)),
    "local_wf": ("local", dict(use_base=True, epochs=20, wind_feats=True)),
    "local_day": ("local", dict(use_base=True, epochs=20, day_ctx=True)),
    "local_wf_day": ("local", dict(use_base=True, epochs=20, wind_feats=True, day_ctx=True)),
    "local_wf_slope": ("local", dict(use_base=True, epochs=20, wind_feats=True, use_slope=True)),
    "local_l9_wf": ("local", dict(use_base=True, epochs=20, wind_feats=True, lags=(4, 3, 2, 1, 0, -1, -2, -3, -4))),
    "sa_l9_wf": ("clim", dict(SA, wind_feats=True, lags=(4, 3, 2, 1, 0, -1, -2, -3, -4))),
    "local_shift.3": ("local", dict(use_base=True, epochs=20, aug_shift=0.3)),
    "local_tjit.5": ("local", dict(use_base=True, epochs=20, aug_tjit=0.5)),
    "local_fdrop.2": ("local", dict(use_base=True, epochs=20, aug_fdrop=0.2)),
    "local_augall": ("local", dict(use_base=True, epochs=30, aug_shift=0.3, aug_tjit=0.5, aug_fdrop=0.1)),
    "ridge_e20": ("ridge", dict(use_base=True, epochs=20)),
    "ridge_mix1": ("ridge", dict(use_base=True, epochs=20, mixup=1.0)),
}
FOLDS = ("jun1", "jun2")


def bases(kind, fold, inp_fit, inp_val, Yf, tf, tv, static, cfg):
    """(base for the fit set, base for the validation set, ridge prediction for validation)."""
    s1 = cv.stage1_cached(fold, inp_fit, Yf, inp_val, static, pipeline.Config(lags=cfg.lags))
    if kind == "ridge":
        return s1["oof"], s1["val"], s1["val"]
    if kind == "clim":
        clim = data.climatology(Yf, tf)
        return clim[data.hour(tf)], clim[data.hour(tv)], s1["val"]
    xf, xv = pipeline.xi_of(inp_fit, static), pipeline.xi_of(inp_val, static)
    m = linear.fit_local_base(xf, Yf, tf)
    return linear.predict_local_base(m, xf, tf), linear.predict_local_base(m, xv, tv), s1["val"]


def run(name, seeds=(0, 1), d=None):
    kind, kw = VARIANTS[name]
    os.makedirs(PRED, exist_ok=True)
    d = d or data.load()
    Y, t, static = d["Ytr"], d["ttr"], d["static"]
    cfg = pipeline.Config(**kw)
    inp = pipeline.build_inputs(d["Xtr"], t, cfg)
    single, ens, blend, t0 = [], [], [], time.time()
    for fold, fit, val in data.folds(t):
        if fold not in FOLDS:
            continue
        inp_fit, inp_val = pipeline.subset(inp, fit), pipeline.subset(inp, val)
        bf, bv, ridge = bases(kind, fold, inp_fit, inp_val, Y[fit], t[fit], t[val], static, cfg)
        clim = data.climatology(Y[fit], t[fit])
        hv = data.hour(t[val])
        preds = []
        for seed in seeds:
            path = os.path.join(PRED, f"{name}_s{seed}_{fold}.npy")
            if os.path.exists(path):
                preds.append(np.load(path))
                continue
            cfg.seed = seed
            net = pipeline.fit_stage2(inp_fit, Y[fit], bf, static, cfg)
            pred = pipeline.predict_stage2(net, inp_val, bv, static, cfg)
            pred[hv == 0] = ridge[hv == 0]
            np.save(path, pred)
            preds.append(pred)
        sc = lambda p: data.score(p, Y[val], t[val], clim)[0]
        single.append(np.mean([sc(p) for p in preds]))
        ens.append(sc(np.mean(preds, 0)))
        blend.append(sc(0.5 * np.mean(preds, 0) + 0.5 * ridge))
    print(f"{name:14s} single {np.mean(single):.4f} | {len(seeds)}-seed {np.mean(ens):.4f} {np.round(ens, 4)} | "
          f"+ridge {np.mean(blend):.4f} {np.round(blend, 4)}  [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    d = data.load()
    for name in sys.argv[1:]:
        run(name, d=d)
