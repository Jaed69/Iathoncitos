"""E12: validate the final recipe end to end (fit -> save -> load -> predict) on the June folds.

Run: python -m train.experiments.e12_recipe
"""
import tempfile
import time

import numpy as np

from downscaling import data, ensemble


def main():
    d = data.load()
    X, Y, t, static = d["Xtr"], d["Ytr"], d["ttr"], d["static"]
    rows = {}
    for fold, fit, val in data.folds(t):
        if fold == "may":
            continue
        t0 = time.time()
        art = ensemble.fit(X[fit], Y[fit], t[fit], static, log=lambda m: None)
        clim = data.climatology(Y[fit], t[fit])
        sc = lambda p: data.score(p, Y[val], t[val], clim)
        blend, ridge, nets = ensemble.predict(art, X[val], t[val], static, parts=True)
        h = data.hour(t[val])
        nets[h == 0] = ridge[h == 0]
        with tempfile.TemporaryDirectory() as tmp:
            ensemble.save(art, tmp)
            again = ensemble.predict(ensemble.load(tmp), X[val], t[val], static)
        out = {"ridge": sc(ridge)[0], "nets": sc(nets)[0], "blend": sc(blend)[0], "blend after save/load": sc(again)[0]}
        for w in (0.2, 0.5):
            out[f"blend ridge weight {w}"] = sc(ensemble.predict(art, X[val], t[val], static, ridge_weight=(w,) * 4))[0]
        print(fold, {k: round(v, 4) for k, v in out.items()}, "ratio", np.round(sc(blend)[1] / sc(blend)[2], 3),
              f"max |diff| after save/load {np.abs(again - blend).max():.3f} [{time.time() - t0:.0f}s]", flush=True)
        for k, v in out.items():
            rows.setdefault(k, []).append(v)
    for k, v in rows.items():
        print(f"{k:26s} {np.mean(v):.4f}")


if __name__ == "__main__":
    main()
