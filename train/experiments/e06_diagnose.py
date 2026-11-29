"""E06: why does everything stall at the ridge level? Learning curve, residual structure,
and a non-linear (RBF on principal components) kernel added to the linear one.

Run: python -m train.experiments.e06_diagnose
"""
import numpy as np
import torch

from downscaling import data, linear

from .e04_kernel import DEV, T64, frames, gram, solve_predict

LAGS = (2, 1, 0, -1, -2)


def rbf_section(W, Xi, Y, t, h, folds):
    print("== 3. linear kernel + RBF kernel on the top-k principal components of the window (+ hour)")
    for k in (10, 30):
        for sig in (1.0, 2.0):
            for g in (0.3, 1.0, 3.0):
                ratios = []
                for name, fit, val in folds:
                    Kff, Kvf = gram(W[fit], W[val], t[fit], t[val])
                    scale = Kff.diagonal().mean()
                    evals, Q = torch.linalg.eigh(Kff)
                    Zf = Q[:, -k:] * evals[-k:].sqrt()                      # PC scores of the fit set
                    Zv = Kvf @ Q[:, -k:] / evals[-k:].sqrt()
                    sdz = Zf.std(0)
                    ang = lambda hh: torch.stack([torch.sin(T64(hh) * 2 * np.pi / 24), torch.cos(T64(hh) * 2 * np.pi / 24)], 1)
                    Zf = torch.cat([Zf / sdz, ang(h[fit]) * 1.5], 1)
                    Zv = torch.cat([Zv / sdz, ang(h[val]) * 1.5], 1)
                    rbf = lambda A, B: torch.exp(-torch.cdist(A, B) ** 2 / (2 * sig * sig * A.shape[1]))
                    Kf = Kff / scale * 4420 + g * 4420 * rbf(Zf, Zf)
                    Kv = Kvf / scale * 4420 + g * 4420 * rbf(Zv, Zf)
                    clim = data.climatology(Y[fit], t[fit])
                    Ya = T64((Y[fit] - clim[h[fit]]).reshape(fit.sum(), -1))
                    my = Ya.mean(0)
                    P = solve_predict(Kf, Kv, Ya - my, (1e4,))[1e4]
                    pred = (P + my).float().cpu().numpy().reshape(-1, 70, 35, 4) + clim[h[val]]
                    z = h[val] == 0
                    pred[z] = linear.predict_pixel_ols(linear.fit_pixel_ols(Xi[fit & (h == 0)], Y[fit & (h == 0)]), Xi[val][z])
                    s, num, den = data.score(pred, Y[val], t[val], clim)
                    ratios.append(num / den)
                    del Kff, Kvf, Kf, Kv
                    torch.cuda.empty_cache()
                print(f"  k={k} sigma={sig} g={g}: mean {1 - np.mean(ratios):.4f} folds {(1 - np.mean(ratios, 1)).round(4)} "
                      f"ratio {np.mean(ratios, 0).round(3)}", flush=True)



def main():
    d = data.load()
    X, Y, t = d["Xtr"], d["Ytr"], d["ttr"]
    h = data.hour(t)
    Xi = data.interp(X, d["static"])
    W = frames(X, t, lags=LAGS)
    folds = data.folds(t)

    import sys
    only3 = "rbf" in sys.argv
    if only3:
        return rbf_section(W, Xi, Y, t, h, folds)
    print("== 1. learning curve of the ridge on jun2 (keep the most recent fraction of the fit set)")
    _, fit, val = folds[2]
    clim = data.climatology(Y[fit], t[fit])
    idx = np.where(fit)[0]
    for frac in (0.25, 0.5, 0.75, 1.0):
        m = np.zeros_like(fit)
        m[idx[int(len(idx) * (1 - frac)):]] = True
        base = linear.fit_linear_base(W[m], Xi[m], Y[m], t[m], 1e4 * frac)
        pred = linear.predict_linear_base(base, W[val], Xi[val], t[val])
        s, num, den = data.score(pred, Y[val], t[val], clim)
        print(f"  recent {frac:.2f} ({m.sum()} h): score {s:.4f} ratio {np.round(num / den, 3)}")

    print("== 2. residual structure of the ridge on jun2")
    base = linear.fit_linear_base(W[fit], Xi[fit], Y[fit], t[fit], 1e4)
    res = linear.predict_linear_base(base, W[val], Xi[val], t[val]) - Y[val]
    tv, hv = t[val], h[val]
    import pandas as pd
    ts = pd.to_datetime(tv, format="%Y%m%d%H")
    pos = {k: i for i, k in enumerate(ts)}
    for lag in (1, 3, 6, 24):
        pairs = [(i, pos[k + pd.Timedelta(hours=lag)]) for i, k in enumerate(ts) if k + pd.Timedelta(hours=lag) in pos]
        same = [(i, j) for i, j in pairs if tv[i][:8] == tv[j][:8]]
        diff = [(i, j) for i, j in pairs if tv[i][:8] != tv[j][:8]]
        for label, pp in (("same day", same), ("other day", diff)):
            if len(pp) < 20:
                continue
            a = res[[i for i, _ in pp]].reshape(len(pp), -1, 4)
            b = res[[j for _, j in pp]].reshape(len(pp), -1, 4)
            corr = (a * b).sum((0, 1)) / np.sqrt((a * a).sum((0, 1)) * (b * b).sum((0, 1)))
            print(f"  lag {lag:2d}h {label:9s} n={len(pp):4d} residual corr {corr.round(2)}")
    r = res.reshape(len(res), -1, 4)
    for v, name in enumerate(data.VARS):
        sv = np.linalg.svd(r[..., v] - r[..., v].mean(0), compute_uv=False) ** 2
        cum = np.cumsum(sv) / sv.sum()
        dom = r[..., v].mean(1)
        print(f"  {name}: residual variance in top 1/5/20 EOFs {cum[0]:.2f}/{cum[4]:.2f}/{cum[19]:.2f}; "
              f"share that is a domain-mean shift {(dom ** 2).mean() / (r[..., v] ** 2).mean():.2f}")

    rbf_section(W, Xi, Y, t, h, folds)


if __name__ == "__main__":
    main()
