"""E05: validation curve per epoch to diagnose over-fitting of the residual U-Net.

Run: python -m train.experiments.e05_curves <fold> <config-name> ...
"""
import sys

import numpy as np

from downscaling import data, pipeline

from . import cv

CONFIGS = {
    "default": dict(),
    "tiny": dict(w=16, wc=16, n_map=4),
    "tiny_drop": dict(w=16, wc=16, n_map=4, drop=0.3, wd=0.1),
    "nobase": dict(use_base=False),
    "lowlr": dict(lr=5e-4),
    "noise": dict(noise=0.3),
}


def main():
    fold, names = sys.argv[1], sys.argv[2:]
    d = data.load()
    Y, t, static = d["Ytr"], d["ttr"], d["static"]
    fit, val = next((f, v) for n, f, v in data.folds(t) if n == fold)
    clim = data.climatology(Y[fit], t[fit])
    for cname in names:
        cfg = pipeline.Config(epochs=30, **CONFIGS[cname])
        inp = pipeline.build_inputs(d["Xtr"], t, cfg)
        inp_fit, inp_val = pipeline.subset(inp, fit), pipeline.subset(inp, val)
        s1 = cv.stage1_cached(fold, inp_fit, Y[fit], inp_val, static, cfg)
        oof, base_val = s1["oof"], s1["val"]
        if not cfg.use_base:                               # standalone net: residual over the climatology
            oof, base_val = clim[data.hour(t[fit])], clim[data.hour(t[val])]
        curve = []

        def on_epoch(ep, net, loss):
            if ep % 2 == 1 or ep < 4:
                pred = pipeline.predict_stage2(net, inp_val, base_val, static, cfg)
                curve.append((ep + 1, round(loss, 3), round(data.score(pred, Y[val], t[val], clim)[0], 4)))

        pipeline.fit_stage2(inp_fit, Y[fit], oof, static, cfg, on_epoch=on_epoch)
        print(f"{cname} (base {data.score(base_val, Y[val], t[val], clim)[0]:.4f}):", curve, flush=True)


if __name__ == "__main__":
    main()
