"""E01: reproduce the diagnosis baselines on the temporal folds.

Run from the repository root: python -m train.experiments.e01_linear
"""
import numpy as np

from downscaling import data, linear

LAGS5 = (2, 1, 0, -1, -2)


def report(name, pred, d, val, clim):
    s, num, den = data.score(pred, d["Ytr"][val], d["ttr"][val], clim)
    s_all = data.score(pred, d["Ytr"][val], d["ttr"][val], clim, scored_only=False)[0]
    print(f"  {name:34s} scored-h {s:.4f} | all-h {s_all:.4f} | rmse {num.round(3)} | den {den.round(3)}")
    return s


def main():
    d = data.load()
    X, Y, t = d["Xtr"], d["Ytr"], d["ttr"]
    h = data.hour(t)
    Xi = data.interp(X, d["static"])
    W5 = data.windows(X, t, LAGS5)
    W3 = W5[:, :3]
    table = {}
    for name, fit, val in data.folds(t):
        print(f"fold {name}: fit {fit.sum()} h, val {val.sum()} h")
        clim = data.climatology(Y[fit], t[fit])
        runs = {"climatology": clim[h[val]]}
        for lam in (3e3, 1e4, 3e4):
            runs[f"ridge3 lam{lam:g}"] = linear.predict_ridge(linear.fit_ridge(W3[fit], Y[fit], t[fit], lam), W3[val], t[val])
            runs[f"ridge5 lam{lam:g}"] = linear.predict_ridge(linear.fit_ridge(W5[fit], Y[fit], t[fit], lam), W5[val], t[val])
            base = linear.fit_linear_base(W5[fit], Xi[fit], Y[fit], t[fit], lam)
            runs[f"ridge5+ols00 lam{lam:g}"] = linear.predict_linear_base(base, W5[val], Xi[val], t[val])
        for key, pred in runs.items():
            table.setdefault(key, []).append(report(key, pred, d, val, clim))
    print("\nmean over folds (scored hours):")
    for key, vals in table.items():
        print(f"  {key:34s} {np.mean(vals):.4f}   {np.round(vals, 4)}")


if __name__ == "__main__":
    main()
