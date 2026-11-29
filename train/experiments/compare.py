"""Paired comparison of two cached validation predictions (cache/preds) with a day-block bootstrap.

Run: python -m train.experiments.compare <model>:<seeds> <model>:<seeds> [--blend]
Example: python -m train.experiments.compare local_wf:0,1 local:0,1 --blend
With --blend each side is mixed with the cached ridge using the ensemble weights, which is how a
member is actually used. Reports score(first) - score(second) per fold with its 90 % interval.
"""
import os
import sys

import numpy as np

from downscaling import data, ensemble

from . import cv

PRED = os.path.join(cv.CACHE, "preds")


def load(spec: str, fold: str) -> np.ndarray:
    model, seeds = spec.split(":")
    return np.mean([np.load(os.path.join(PRED, f"{model}_s{s}_{fold}.npy")) for s in seeds.split(",")], 0)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    blend = "--blend" in sys.argv
    d = data.load()
    Y, t = d["Ytr"], d["ttr"]
    w = np.asarray(ensemble.RIDGE_WEIGHT, np.float32)
    for fold, fit, val in data.folds(t):
        if not all(os.path.exists(os.path.join(PRED, f"{a.split(':')[0]}_s{a.split(':')[1].split(',')[0]}_{fold}.npy"))
                   for a in args):
            continue
        clim = data.climatology(Y[fit], t[fit])
        a, b = (load(s, fold) for s in args)
        if blend:
            ridge = np.load(os.path.join(PRED, f"ridge5_s0_{fold}.npy"))
            a, b = w * ridge + (1 - w) * a, w * ridge + (1 - w) * b
        r = data.paired_bootstrap(a, b, Y[val], t[val], clim)
        sa, sb = (data.score(p, Y[val], t[val], clim)[0] for p in (a, b))
        print(f"  {fold:5s} {args[0]} {sa:.4f} vs {args[1]} {sb:.4f}  delta {r['delta']:+.4f} "
              f"[{r['lo']:+.4f}, {r['hi']:+.4f}]  P(better) {r['p_better']:.2f}")


if __name__ == "__main__":
    main()
