"""E10: ensemble study from the cached validation predictions (cache/preds).

Run: python -m train.experiments.e10_blend <group>=<model>:<seeds> ...
Example: python -m train.experiments.e10_blend ridge=ridge5:0 net=sa48:0,1,2,3
Reports each group, the equal-weight blend and the best per-variable weights of the first two groups.
"""
import os
import sys

import numpy as np

from downscaling import data

from . import cv

PRED = os.path.join(cv.CACHE, "preds")


def main():
    groups = {}
    for arg in sys.argv[1:]:
        g, spec = arg.split("=")
        model, seeds = spec.split(":")
        groups[g] = (model, seeds.split(","))
    d = data.load()
    Y, t = d["Ytr"], d["ttr"]
    h = data.hour(t)
    R = {}                                                 # label -> list over folds of ratio (4,)
    grid = np.linspace(0, 1, 11)
    wr = {w: [] for w in grid}
    for fold, fit, val in data.folds(t):
        clim = data.climatology(Y[fit], t[fit])
        keep = h[val] % 3 == 0
        yv = Y[val][keep]
        den = data.rmse(clim[h[val]][keep], yv)
        P = {g: np.mean([np.load(os.path.join(PRED, f"{m}_s{s}_{fold}.npy"))[keep] for s in seeds], 0)
             for g, (m, seeds) in groups.items()}
        for g, (m, seeds) in groups.items():
            R.setdefault(g, []).append(data.rmse(P[g], yv) / den)
            if len(seeds) > 1:
                one = np.load(os.path.join(PRED, f"{m}_s{seeds[0]}_{fold}.npy"))[keep]
                R.setdefault(g + " (1 seed)", []).append(data.rmse(one, yv) / den)
        R.setdefault("equal blend", []).append(data.rmse(np.mean(list(P.values()), 0), yv) / den)
        a, b = list(P)[:2]
        for w in grid:
            wr[w].append(data.rmse(w * P[a] + (1 - w) * P[b], yv) / den)
    for label, r in R.items():
        print(f"  {label:22s} mean {1 - np.mean(r):.4f} folds {(1 - np.mean(r, 1)).round(4)} ratio {np.mean(r, 0).round(3)}")
    M = np.array([np.mean(wr[w], 0) for w in grid])        # (weights, 4)
    best = grid[M.argmin(0)]
    a, b = list(groups)[:2]
    print(f"  weight of '{a}' vs '{b}' per variable {dict(zip(data.VARS, best.round(1)))} -> mean {1 - M.min(0).mean():.4f}")
    print("  ratio by weight:", {round(float(w), 1): M[i].round(3).tolist() for i, w in enumerate(grid) if i % 2 == 0})


if __name__ == "__main__":
    main()
