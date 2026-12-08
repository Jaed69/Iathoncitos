"""E17: transductive self-training, simulated on the June folds.

The teacher is the cached recipe blend on the validation block (made without its labels). A student `local`
net (the recipe member local5) is trained on fit block (X, Y) + validation block (X, teacher), the pseudo
samples weighted by `pw` in the loss. The student is then judged inside the blend (1-w)*recipe + w*student,
with w chosen on one fold and applied to the other (paired day-block bootstrap, scored hours).

Run: python -m train.experiments.e17_selftrain [train|report]   (caches cache/preds/t6_<variant>_s<seed>_<fold>.npy)
"""
import os
import sys
import time

import numpy as np

from downscaling import data, ensemble, linear, pipeline

from . import cv

PRED = os.path.join(cv.CACHE, "preds")
FOLDS = ("jun1", "jun2")
VARIANTS = {"pw1": 1.0, "pw05": 0.5}                          # pseudo-label weight in the loss
SEEDS = (0, 1)
WS = (0.2, 0.35, 0.5)


def path(variant, seed, fold):
    return os.path.join(PRED, f"t6_{variant}_s{seed}_{fold}.npy")


def train(d):
    Y, t, static = d["Ytr"], d["ttr"], d["static"]
    cfg = pipeline.Config(lags=ensemble.L5, epochs=20)
    inp = pipeline.build_inputs(d["Xtr"], t, cfg)
    for fold, fit, val in data.folds(t):
        if fold not in FOLDS:
            continue
        jobs = [(v, s) for v in VARIANTS for s in SEEDS if not os.path.exists(path(v, s, fold))]
        if not jobs:
            continue
        inp_fit, inp_val = pipeline.subset(inp, fit), pipeline.subset(inp, val)
        xf, xv = pipeline.xi_of(inp_fit, static), pipeline.xi_of(inp_val, static)
        m = linear.fit_local_base(xf, Y[fit], t[fit])
        bf, bv = linear.predict_local_base(m, xf, t[fit]), linear.predict_local_base(m, xv, t[val])
        teacher = np.load(os.path.join(PRED, f"recipe_s0_{fold}.npy"), mmap_mode="r")
        inp_all = {"W": np.concatenate([inp_fit["W"], inp_val["W"]]), "t": np.concatenate([t[fit], t[val]]),
                   "i0": inp_fit["i0"]}
        Y_all = np.concatenate([Y[fit], teacher]).astype(np.float32)
        b_all = np.concatenate([bf, bv]).astype(np.float32)
        hv = data.hour(t[val])
        for v, s in jobs:
            t0 = time.time()
            cfg.seed = s
            sw = np.concatenate([np.ones(int(fit.sum())), np.full(int(val.sum()), VARIANTS[v])])
            net = pipeline.fit_stage2(inp_all, Y_all, b_all, static, cfg, sample_w=sw)
            pred = pipeline.predict_stage2(net, inp_val, bv, static, cfg)
            pred[hv == 0] = teacher[hv == 0]
            np.save(path(v, s, fold), pred)
            print(f"{fold} {v} seed {s} done [{time.time() - t0:.0f}s]", flush=True)


def report(d):
    Y, t = d["Ytr"], d["ttr"]
    S = {}
    for fold, fit, val in data.folds(t):
        if fold in FOLDS:
            S[fold] = dict(y=Y[val], t=t[val], clim=data.climatology(Y[fit], t[fit]),
                           rec=np.load(os.path.join(PRED, f"recipe_s0_{fold}.npy")))
    keep = lambda f: data.hour(S[f]["t"]) % data.SCORED_EVERY == 0
    sc = lambda p, f: data.score(p, S[f]["y"], S[f]["t"], S[f]["clim"])[0]
    for f in S:
        print(f"{f}: recipe {sc(S[f]['rec'], f):.4f}")
    for v in VARIANTS:
        for f in S:
            S[f]["stu"] = np.mean([np.load(path(v, s, f)) for s in SEEDS], 0)
            e, eb = (S[f]["stu"] - S[f]["y"])[keep(f)], (S[f]["rec"] - S[f]["y"])[keep(f)]
            corr = (e * eb).mean((0, 1, 2)) / np.sqrt((e ** 2).mean((0, 1, 2)) * (eb ** 2).mean((0, 1, 2)))
            print(f"{v} {f}: solo {sc(S[f]['stu'], f):.4f} err-corr vs recipe {corr.round(3)} (mean {corr.mean():.3f})")
        mix = lambda f, w: (1 - w) * S[f]["rec"] + w * S[f]["stu"]
        for f in S:
            for w in WS:
                r = data.paired_bootstrap(mix(f, w), S[f]["rec"], S[f]["y"], S[f]["t"], S[f]["clim"])
                print(f"  {v} {f} w={w}: delta {r['delta']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] P {r['p_better']:.2f}")
        for a, b in (("jun1", "jun2"), ("jun2", "jun1")):
            w = max(WS, key=lambda w: sc(mix(a, w), a))
            r = data.paired_bootstrap(mix(b, w), S[b]["rec"], S[b]["y"], S[b]["t"], S[b]["clim"])
            print(f"  {v} w chosen on {a} = {w} -> {b}: delta {r['delta']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] P {r['p_better']:.2f}")


if __name__ == "__main__":
    d = data.load()
    mode = sys.argv[1] if len(sys.argv) > 1 else "train"
    if mode == "train":
        train(d)
    report(d) if mode in ("train", "report") and all(
        os.path.exists(path(v, s, f)) for v in VARIANTS for s in SEEDS for f in FOLDS) else None
