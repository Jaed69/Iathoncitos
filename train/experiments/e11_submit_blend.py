"""E11: train on ALL data, cache test predictions per model and write blended submissions.

Run: python -m train.experiments.e11_submit_blend <model> <seeds...>
Test predictions go to cache/test/<model>_s<seed>.npy (ridge: cache/test/ridge5_tau<tau>.npy).
"""
import os
import sys

import numpy as np

from downscaling import data, linear, pipeline, submit

from . import cv
from .e09_preds import MODELS

TEST = os.path.join(cv.CACHE, "test")


def ridge_test(d, cfg, tau=None):
    path = os.path.join(TEST, f"ridge{len(cfg.lags)}_tau{tau}.npy")
    if os.path.exists(path):
        return np.load(path)
    st = d["static"]
    tr, te = pipeline.build_inputs(d["Xtr"], d["ttr"], cfg), pipeline.build_inputs(d["Xte"], d["tte"], cfg)
    base = linear.fit_linear_base(pipeline.window_of(tr, cfg), pipeline.xi_of(tr, st), d["Ytr"], d["ttr"], cfg.lam, tau)
    pred = pipeline.predict_stage1(base, te, st, cfg)
    np.save(path, pred)
    return pred


def net_test(d, name, seed):
    path = os.path.join(TEST, f"{name}_s{seed}.npy")
    if os.path.exists(path):
        return np.load(path)
    cfg = pipeline.Config(seed=seed, **MODELS[name])
    assert not cfg.use_base, "only stand-alone nets here"
    st = d["static"]
    tr, te = pipeline.build_inputs(d["Xtr"], d["ttr"], cfg), pipeline.build_inputs(d["Xte"], d["tte"], cfg)
    clim = data.climatology(d["Ytr"], d["ttr"])
    net = pipeline.fit_stage2(tr, d["Ytr"], clim[data.hour(d["ttr"])], st, cfg)
    pred = pipeline.predict_stage2(net, te, clim[data.hour(d["tte"])], st, cfg)
    h = data.hour(d["tte"])
    pred[h == 0] = ridge_test(d, pipeline.Config(lags=cfg.lags))[h == 0]
    np.save(path, pred)
    return pred


def main():
    name, seeds = sys.argv[1], [int(s) for s in sys.argv[2:]]
    os.makedirs(TEST, exist_ok=True)
    os.makedirs("submissions", exist_ok=True)
    d = data.load()
    ridge = ridge_test(d, pipeline.Config())
    net = np.mean([net_test(d, name, s) for s in seeds], 0)
    w = np.array([0.5, 0.7, 0.5, 0.5], np.float32)        # ridge weight per variable (RH, T, U, V), from the folds
    submit.write_submission(net, d["tte"], f"submissions/{name}_x{len(seeds)}.csv")
    submit.write_submission(w * ridge + (1 - w) * net, d["tte"], f"submissions/blend_ridge_{name}_x{len(seeds)}.csv")
    print("written", name, seeds)


if __name__ == "__main__":
    main()
