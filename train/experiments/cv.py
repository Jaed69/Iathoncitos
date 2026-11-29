"""Shared cross-validation runner for the experiments.

Stage-1 results (base model and out-of-fold predictions) are cached under cache/
because they only depend on the fold, the lags and lambda.
"""
import os
import pickle
import time

import numpy as np

from downscaling import data, pipeline

CACHE = os.path.join(os.path.dirname(__file__), "..", "..", "cache")


def stage1_cached(name, inp_fit, Y_fit, inp_val, static, cfg):
    os.makedirs(CACHE, exist_ok=True)
    key = f"{name}_l{'_'.join(map(str, cfg.lags))}_lam{cfg.lam:g}_k{cfg.oof_blocks}.pkl"
    path = os.path.join(CACHE, key)
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    s1 = pipeline.fit_stage1(inp_fit, Y_fit, static, cfg)
    out = {"oof": s1["oof"], "val": pipeline.predict_stage1(s1["base"], inp_val, static, cfg)}
    pickle.dump(out, open(path, "wb"))
    return out


def run(cfg, label, d=None, fold_names=("may", "jun1", "jun2"), seeds=(0,), verbose=False):
    """Train on every fold and print the official metric on the scored hours."""
    d = d or data.load()
    Y, t, static = d["Ytr"], d["ttr"], d["static"]
    inp = pipeline.build_inputs(d["Xtr"], t, cfg)
    scores, blends, rows, t0 = [], [], [], time.time()
    for name, fit, val in data.folds(t):
        if name not in fold_names:
            continue
        inp_fit, inp_val = pipeline.subset(inp, fit), pipeline.subset(inp, val)
        s1 = stage1_cached(name, inp_fit, Y[fit], inp_val, static, cfg)
        clim = data.climatology(Y[fit], t[fit])
        preds = []
        hf, hv = data.hour(t[fit]), data.hour(t[val])
        # A stand-alone net corrects the climatology instead of the linear base.
        oof, base_val = (s1["oof"], s1["val"]) if cfg.use_base else (clim[hf], clim[hv])
        for seed in seeds:
            cfg.seed = seed
            net = pipeline.fit_stage2(inp_fit, Y[fit], oof, static, cfg, log=print if verbose else None)
            preds.append(pipeline.predict_stage2(net, inp_val, base_val, static, cfg))
        pred = np.mean(preds, 0)
        pred[hv == 0] = s1["val"][hv == 0]                 # hour 00 always comes from the per-pixel OLS
        s, num, den = data.score(pred, Y[val], t[val], clim)
        sb = data.score(s1["val"], Y[val], t[val], clim)[0]
        blend = data.score(0.5 * pred + 0.5 * s1["val"], Y[val], t[val], clim)[0]
        scores.append(s)
        blends.append(blend)
        rows.append(f"  {name:5s} {s:.4f} (base {sb:.4f}, 50/50 blend {blend:.4f}) ratio {np.round(num / den, 3)} rmse {num.round(3)}")
    print(f"{label:40s} mean {np.mean(scores):.4f}  {np.round(scores, 4)}  blend {np.mean(blends):.4f}  [{time.time() - t0:.0f}s]", flush=True)
    if verbose:
        print("\n".join(rows), flush=True)
    return float(np.mean(scores)), scores
