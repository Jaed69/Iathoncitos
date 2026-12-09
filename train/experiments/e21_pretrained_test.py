"""E21: pretrained-encoder members trained on the FULL train set, predicting the test hours (before any blend/offset).

Same procedure as `ensemble.fit` for a `local` member (base = linear.fit_local_base on all data, lags L9, member_config).
Run: python -m train.experiments.e21_pretrained_test <variant>[@seeds] ...    (log: cache/e21.log via shell redirect)
Output: cache/test_parts/<prefix>_s<seed>.npy, (792, 70, 35, 4) float32, order of data.load()["tte"]; comparable to one net
inside cache/test_parts/v2_nets.npy. Existing files are skipped. Variants come from e20_pretrained.VARIANTS.
"""
import gc
import os
import sys
import time

import numpy as np
import torch

from downscaling import data, ensemble, linear, pipeline, pretrained

from . import cv
from .e20_pretrained import VARIANTS

PARTS = os.path.join(cv.CACHE, "test_parts")


def out_path(name, seed):
    prefix = "cnx" if name == "cnx" else f"pt_{name}"
    return os.path.join(PARTS, f"{prefix}_s{seed}.npy")


def train_test(d, name, seeds):
    _, bb, over = VARIANTS[name]
    X, Y, t, static, Xte, tte = d["Xtr"], d["Ytr"], d["ttr"], d["static"], d["Xte"], d["tte"]
    cfg = ensemble.member_config(dict(lags=ensemble.L9, **over))
    inp, inp_te = pipeline.build_inputs(X, t, cfg), pipeline.build_inputs(Xte, tte, cfg)
    xi = pipeline.xi_of(inp, static)
    m = linear.fit_local_base(xi, Y, t)
    base, base_te = linear.predict_local_base(m, xi, t), linear.predict_local_base(m, pipeline.xi_of(inp_te, static), tte)
    for seed in seeds:
        p = out_path(name, seed)
        if os.path.exists(p):
            continue
        t0 = time.time()
        cfg.seed = seed
        with pretrained.use(bb["arch"], bb.get("freeze_stages", 0), bb.get("enc_lr_mult", 0.25)):
            net = pipeline.fit_stage2(inp, Y, base, static, cfg, log=lambda s: print(s, flush=True))
            pred = pipeline.predict_stage2(net, inp_te, base_te, static, cfg).astype(np.float32)
        np.save(p, pred)
        print(f"{name} s{seed} test {pred.shape} done [{time.time() - t0:.0f}s]", flush=True)
        del net
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    d = data.load()
    for arg in sys.argv[1:]:
        name, _, sd = arg.partition("@")
        train_test(d, name, tuple(int(k) for k in sd.split(",")) if sd else (0,))
