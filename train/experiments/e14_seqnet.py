"""E14: run-level sequence net (one sample = one UTC day), measured as a member of the recipe blend.

Variants (seeds 0..n): seq = time mixing at the coarse features and the U-Net bottleneck, seqall = at every level,
seqsw = like seq with scored hours weighted 3x. Validation predictions go to cache/preds/<variant>_s<seed>_<fold>.npy.
The member is added to the cached recipe blend (recipe_s0_<fold>) with a per-variable weight chosen on one June fold
and applied to the other, with the paired day-block bootstrap of `data.paired_bootstrap`.

Run: python -m train.experiments.e14_seqnet <variant> [<variant> ...] [--seeds 2]   (log: cache/e14.log)
"""
import os
import sys
import time

import numpy as np

from downscaling import data, linear, seqnet

from . import cv

PRED = os.path.join(cv.CACHE, "preds")
LOG = os.path.join(cv.CACHE, "e14.log")
VARIANTS = {
    "seq": dict(tmix="bottleneck"),
    "seqall": dict(tmix="all", bs=3),
    "seqcoarse": dict(tmix="coarse"),
    "seqsw": dict(tmix="bottleneck", scored_weight=3.0),
}
FOLDS = ("jun1", "jun2")


def log(msg):
    print(msg, flush=True)
    with open(LOG, "a") as f:
        f.write(msg + "\n")


def train_variant(name, seeds, d, S):
    cfgs = VARIANTS[name]
    X, Y, t, static = d["Xtr"], d["Ytr"], d["ttr"], d["static"]
    frames, slot = S["frames"], S["slot"]
    D = len(frames)
    h = data.hour(t)
    for fold, fit, val in data.folds(t):
        if fold not in FOLDS:
            continue
        clim = data.climatology(Y[fit], t[fit])
        m = linear.fit_local_base(S["xi"][fit], Y[fit], t[fit])
        base = seqnet.to_days(linear.predict_local_base(m, S["xi"], t), slot, D)
        Yd = seqnet.to_days(Y, slot, D)
        mask = np.zeros(D * 24, bool)
        mask[slot[fit & (h != 0)]] = True                       # hour 00 comes from the OLS, never from the net
        mask = mask.reshape(D, 24)
        hv = h[val]
        ridge = np.load(os.path.join(PRED, f"ridge5_s0_{fold}.npy"))
        for seed in seeds:
            path = os.path.join(PRED, f"{name}_s{seed}_{fold}.npy")
            if os.path.exists(path):
                continue
            cfg = seqnet.SeqConfig(seed=seed, **cfgs)
            t0 = time.time()
            net = seqnet.fit(frames, Yd, base, mask, clim, static, cfg, log=log)
            days_val = np.unique(slot[val] // 24)
            out = seqnet.predict(net, frames[days_val], base[days_val], static, cfg)
            full = np.zeros((D, 24) + out.shape[2:], np.float32)
            full[days_val] = out
            pred = full.reshape((D * 24,) + out.shape[2:])[slot[val]]
            pred[hv == 0] = ridge[hv == 0]
            np.save(path, pred)
            sc = data.score(pred, Y[val], t[val], clim)[0]
            log(f"{name} seed {seed} {fold}: score {sc:.4f} [{time.time() - t0:.0f}s]")


def report(name, seeds, d):
    Y, t = d["Ytr"], d["ttr"]
    S = {}
    for fold, fit, val in data.folds(t):
        if fold not in FOLDS:
            continue
        paths = [os.path.join(PRED, f"{name}_s{s}_{fold}.npy") for s in seeds]
        if not all(os.path.exists(p) for p in paths):
            continue
        S[fold] = dict(m=np.mean([np.load(p, mmap_mode="r") for p in paths], 0), blend=np.load(os.path.join(PRED, f"recipe_s0_{fold}.npy"), mmap_mode="r"),
                       y=Y[val], t=t[val], clim=data.climatology(Y[fit], t[fit]),
                       singles=[data.score(np.load(p, mmap_mode="r"), Y[val], t[val], data.climatology(Y[fit], t[fit]))[0] for p in paths])
    keep = lambda f: data.hour(S[f]["t"]) % 3 == 0
    ratio = lambda p, f: data.rmse(p[keep(f)], S[f]["y"][keep(f)]) / data.rmse(
        S[f]["clim"][data.hour(S[f]["t"])][keep(f)], S[f]["y"][keep(f)])
    grid = np.linspace(0, 0.6, 13)
    for f, A in S.items():
        sa, sb = (data.score(A[k], A["y"], A["t"], A["clim"])[0] for k in ("m", "blend"))
        e, eb = (A["m"] - A["y"])[keep(f)], (A["blend"] - A["y"])[keep(f)]
        corr = (e * eb).mean((0, 1, 2)) / np.sqrt((e ** 2).mean((0, 1, 2)) * (eb ** 2).mean((0, 1, 2)))
        log(f"{name} {len(seeds)}-seed {f}: alone {sa:.4f} (single seeds {np.round(A['singles'], 4)}), recipe blend {sb:.4f}, "
            f"err-corr with blend {corr.round(2)}, mean {corr.mean():.2f}")
    for f, g in (("jun1", "jun2"), ("jun2", "jun1")):
        if f not in S or g not in S:
            continue
        A, B = S[f], S[g]
        R = np.array([ratio((1 - a) * A["blend"] + a * A["m"], f) for a in grid])
        w = grid[R.argmin(0)]
        r = data.paired_bootstrap((1 - w) * B["blend"] + w * B["m"], B["blend"], B["y"], B["t"], B["clim"])
        log(f"{name} weight per variable from {f} {w} -> {g}: delta {r['delta']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] P {r['p_better']:.2f}")
        for a in (0.2, 0.3):
            r = data.paired_bootstrap((1 - a) * B["blend"] + a * B["m"], B["blend"], B["y"], B["t"], B["clim"])
            log(f"{name} fixed weight {a} on {g}: delta {r['delta']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] P {r['p_better']:.2f}")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    n = int(sys.argv[sys.argv.index("--seeds") + 1]) if "--seeds" in sys.argv else 2
    args = [a for a in args if a not in (str(n),)] if "--seeds" in sys.argv else args
    d = data.load()
    t = d["ttr"]
    frames, slot = seqnet.day_frames(d["Xtr"], t)
    S = {"frames": frames, "slot": slot, "xi": data.interp(d["Xtr"], d["static"])}
    for name in args:
        train_variant(name, range(n), d, S)
        report(name, range(n), d)


if __name__ == "__main__":
    main()
