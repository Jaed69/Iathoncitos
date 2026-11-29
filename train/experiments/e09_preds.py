"""E09: save validation predictions of several models on every fold, to study ensembles.

Run: python -m train.experiments.e09_preds <model> [seeds...]
Predictions go to cache/preds/<model>_s<seed>_<fold>.npy
"""
import os
import sys

import numpy as np

from downscaling import data, pipeline

from . import cv

MODELS = {
    "sa48": dict(use_base=False, epochs=20),
    "sa48_l3": dict(use_base=False, epochs=20, lags=(2, 1, 0)),
    "sa48_l9": dict(use_base=False, epochs=20, lags=(4, 3, 2, 1, 0, -1, -2, -3, -4)),
    "sa48_slope": dict(use_base=False, epochs=20, use_slope=True),
    "sa48_noise": dict(use_base=False, epochs=20, noise=0.2),
    "sa48_drop3": dict(use_base=False, epochs=30, drop=0.3),
    "sa96": dict(use_base=False, epochs=20, w=96, wc=96, drop=0.2),
    "res48_e8": dict(use_base=True, epochs=8),
}
PRED = os.path.join(cv.CACHE, "preds")


def main():
    name, seeds = sys.argv[1], [int(s) for s in sys.argv[2:]] or [0]
    os.makedirs(PRED, exist_ok=True)
    d = data.load()
    Y, t, static = d["Ytr"], d["ttr"], d["static"]
    cfg = pipeline.Config(**MODELS[name])
    inp = pipeline.build_inputs(d["Xtr"], t, cfg)
    for fold, fit, val in data.folds(t):
        inp_fit, inp_val = pipeline.subset(inp, fit), pipeline.subset(inp, val)
        s1 = cv.stage1_cached(fold, inp_fit, Y[fit], inp_val, static, pipeline.Config(lags=cfg.lags))
        clim = data.climatology(Y[fit], t[fit])
        hf, hv = data.hour(t[fit]), data.hour(t[val])
        oof, base_val = (s1["oof"], s1["val"]) if cfg.use_base else (clim[hf], clim[hv])
        np.save(os.path.join(PRED, f"ridge{len(cfg.lags)}_s0_{fold}.npy"), s1["val"])
        for seed in seeds:
            path = os.path.join(PRED, f"{name}_s{seed}_{fold}.npy")
            if os.path.exists(path):
                continue
            cfg.seed = seed
            net = pipeline.fit_stage2(inp_fit, Y[fit], oof, static, cfg)
            pred = pipeline.predict_stage2(net, inp_val, base_val, static, cfg)
            pred[hv == 0] = s1["val"][hv == 0]
            np.save(path, pred)
            print(f"{name} seed {seed} {fold}: {data.score(pred, Y[val], t[val], clim)[0]:.4f}", flush=True)


if __name__ == "__main__":
    main()
