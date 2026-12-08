"""E16: BatchNorm + squeeze-excite U-Net (`downscaling.senet`) as a structurally different blend member.

Variants: centred (lags 2..-2) and past (lags 6, 3, 2, 1, 0 hours back). Predictions go to
cache/preds/senet_<variant>_s<seed>_<fold>.npy (hour 00 taken from the ridge, as in e13/e14) and existing files are
skipped. The member is added to the cached recipe blend (recipe_s0_<fold>) with a per-variable weight chosen on one
June fold and applied to the other, scored with `data.paired_bootstrap`.

Run: python -m train.experiments.e16_senet [centred] [past] [--seeds 2]   (log: cache/e16.log)
"""
import os
import sys
import time

import numpy as np

from downscaling import data, senet

from . import cv

PRED = os.path.join(cv.CACHE, "preds")
LOG = os.path.join(cv.CACHE, "e16.log")
VARIANTS = {"centred": (2, 1, 0, -1, -2), "past": (6, 3, 2, 1, 0)}
FOLDS = ("jun1", "jun2")


def log(msg):
    print(msg, flush=True)
    with open(LOG, "a") as f:
        f.write(msg + "\n")


def path(name, seed, fold):
    return os.path.join(PRED, f"senet_{name}_s{seed}_{fold}.npy")


def train_variant(name, seeds, d):
    X, Y, t, static = d["Xtr"], d["Ytr"], d["ttr"], d["static"]
    todo = [(f, s) for f in FOLDS for s in seeds if not os.path.exists(path(name, s, f))]
    if not todo:
        return
    inp = senet.inputs(X, t, static, VARIANTS[name])
    h = data.hour(t)
    for fold, fit, val in data.folds(t):
        if fold not in FOLDS:
            continue
        clim = data.climatology(Y[fit], t[fit])
        use = fit & (h != 0)                                    # hour 00 comes from the ridge, never from the net
        ridge = np.load(os.path.join(PRED, f"ridge5_s0_{fold}.npy"), mmap_mode="r")
        for seed in seeds:
            if os.path.exists(path(name, seed, fold)):
                continue
            t0 = time.time()
            net = senet.fit(inp[use], Y[use], t[use], clim, static, senet.SEConfig(lags=VARIANTS[name], seed=seed), log=log)
            pred = senet.predict(net, inp[val], t[val], static)
            pred[h[val] == 0] = ridge[h[val] == 0]
            np.save(path(name, seed, fold), pred.astype(np.float32))
            log(f"senet_{name} seed {seed} {fold}: score {data.score(pred, Y[val], t[val], clim)[0]:.4f} [{time.time() - t0:.0f}s]")


def report(name, seeds, d):
    Y, t = d["Ytr"], d["ttr"]
    S = {}
    for fold, fit, val in data.folds(t):
        if fold not in FOLDS or not all(os.path.exists(path(name, s, fold)) for s in seeds):
            continue
        clim = data.climatology(Y[fit], t[fit])
        preds = [np.load(path(name, s, fold)) for s in seeds]
        S[fold] = dict(m=np.mean(preds, 0), blend=np.load(os.path.join(PRED, f"recipe_s0_{fold}.npy"), mmap_mode="r"),
                       y=Y[val], t=t[val], clim=clim, singles=[data.score(p, Y[val], t[val], clim)[0] for p in preds])
    keep = lambda f: data.hour(S[f]["t"]) % 3 == 0
    ratio = lambda p, f: data.rmse(p[keep(f)], S[f]["y"][keep(f)]) / data.rmse(
        S[f]["clim"][data.hour(S[f]["t"])][keep(f)], S[f]["y"][keep(f)])
    grid = np.linspace(0, 0.6, 13)
    for f, A in S.items():
        sa, sb = (data.score(A[k], A["y"], A["t"], A["clim"])[0] for k in ("m", "blend"))
        e, eb = (A["m"] - A["y"])[keep(f)], (np.asarray(A["blend"]) - A["y"])[keep(f)]
        corr = (e * eb).mean((0, 1, 2)) / np.sqrt((e ** 2).mean((0, 1, 2)) * (eb ** 2).mean((0, 1, 2)))
        log(f"senet_{name} {len(seeds)}-seed {f}: alone {sa:.4f} (single seeds {np.round(A['singles'], 4)}), recipe blend {sb:.4f}, "
            f"err-corr with blend {corr.round(2)}, mean {corr.mean():.2f}")
    for f, g in (("jun1", "jun2"), ("jun2", "jun1")):
        if f not in S or g not in S:
            continue
        A, B = S[f], S[g]
        R = np.array([ratio((1 - a) * A["blend"] + a * A["m"], f) for a in grid])
        w = grid[R.argmin(0)]
        r = data.paired_bootstrap((1 - w) * B["blend"] + w * B["m"], B["blend"], B["y"], B["t"], B["clim"])
        log(f"senet_{name} weight per variable from {f} {w} -> {g}: delta {r['delta']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] P {r['p_better']:.2f}")
        for a in (0.2, 0.3):
            r = data.paired_bootstrap((1 - a) * B["blend"] + a * B["m"], B["blend"], B["y"], B["t"], B["clim"])
            log(f"senet_{name} fixed weight {a} on {g}: delta {r['delta']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] P {r['p_better']:.2f}")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--") and not a.isdigit()]
    n = int(sys.argv[sys.argv.index("--seeds") + 1]) if "--seeds" in sys.argv else 2
    d = data.load()
    for name in args or list(VARIANTS):
        train_variant(name, range(n), d)
        report(name, range(n), d)


if __name__ == "__main__":
    main()
