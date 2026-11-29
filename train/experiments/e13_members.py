"""E13: structurally different ensemble members, screened against the current blend.

Members (all from the official training data only):
- ridgeuv: the ridge with U and V taken from a second ridge on the nonlinear wind channels.
- knn: analogs, the distance-weighted mean of the WRF anomalies of the k most similar GFS windows.
- gbm: LightGBM from the leading GFS principal components to the leading WRF EOF scores.
A member is worth adding only if its errors differ from the blend (error correlation well below
the 0.81-0.94 between current members) and the gain repeats when the weight is chosen on the
other fold.

Run: python -m train.experiments.e13_members            (writes cache/preds/<member>_s0_<fold>.npy)
"""
import os

import numpy as np

from downscaling import data, ensemble, features, linear

from . import cv

PRED = os.path.join(cv.CACHE, "preds")
LAGS = (2, 1, 0, -1, -2)
NETS = ["local_s0", "local_s1", "local_pix_s0", "local_pix_s1", "sa_l9_s0", "sa_l9_s1", "sa48_s0", "sa48_s1"]


def pcs(A_fit, A_val, k):
    mu = A_fit.mean(0)
    _, s, vt = np.linalg.svd(A_fit - mu, full_matrices=False)
    return (A_fit - mu) @ vt[:k].T, (A_val - mu) @ vt[:k].T, vt[:k]


def ridge_uv(W, Ww, Y, t, fit, val, ridge):
    m = linear.fit_ridge(Ww[fit], Y[fit][..., 2:], t[fit], ensemble.WIND_LAM)
    out = ridge.copy()
    uv = linear.predict_ridge(m, Ww[val], t[val])
    keep = data.hour(t[val]) != 0
    out[keep, ..., 2:] = uv[keep]
    return out


def knn(Zf, Zv, Yf_anom, hf, hv, clim, k=15):
    out = np.empty((len(Zv),) + Yf_anom.shape[1:], np.float32)
    for i in range(len(Zv)):
        cand = np.where(np.abs((hf - hv[i] + 12) % 24 - 12) <= 1)[0]       # same UTC hour +-1
        dist = np.linalg.norm(Zf[cand] - Zv[i], axis=1)
        near = np.argsort(dist)[:k]
        w = np.exp(-(dist[near] / (dist[near].mean() + 1e-8)) ** 2)
        out[i] = np.tensordot(w / w.sum(), Yf_anom[cand[near]], 1) + clim[hv[i]]
    return out


def gbm(Zf, Zv, Yf_anom, hf, hv, clim, k=40):
    import lightgbm as lgb
    hours = lambda h: np.stack([np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24), h], 1)
    Af, Av = np.hstack([Zf, hours(hf)]), np.hstack([Zv, hours(hv)])
    out = np.empty((len(Zv),) + Yf_anom.shape[1:], np.float32)
    for v in range(4):
        T = Yf_anom[..., v].reshape(len(Zf), -1)
        sf, _, basis = pcs(T, T[:1], k)
        pred = np.stack([lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=8, min_child_samples=20,
                                           subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=5.0,
                                           verbose=-1, random_state=0).fit(Af, sf[:, j]).predict(Av)
                         for j in range(k)], 1)
        out[..., v] = (pred @ basis + T.mean(0)).reshape(len(Zv), 70, 35)
    return out + clim[hv]


def main():
    d = data.load()
    X, Y, t = d["Xtr"], d["Ytr"], d["ttr"]
    h = data.hour(t)
    W, Ww = data.windows(X, t, LAGS), data.windows(features.wind_channels(X, t), t, LAGS)
    rw = np.asarray(ensemble.RIDGE_WEIGHT, np.float32)
    S = {}
    for fold, fit, val in data.folds(t):
        if fold == "may":
            continue
        clim = data.climatology(Y[fit], t[fit])
        ridge = np.load(os.path.join(PRED, f"ridge5_s0_{fold}.npy"))
        nets = np.mean([np.load(os.path.join(PRED, f"{m}_{fold}.npy")) for m in NETS], 0)
        xc = data.climatology(W[fit], t[fit])
        sd = (W[fit] - xc[h[fit]]).std((0, 1, 2, 3))
        flat = lambda m: ((W[m] - xc[h[m]]) / sd).reshape(int(m.sum()), -1)
        Zf, Zv, _ = pcs(flat(fit), flat(val), 40)
        anom = Y[fit] - clim[h[fit]]
        members = {"ridgeuv": ridge_uv(W, Ww, Y, t, fit, val, ridge),
                   "knn": knn(Zf, Zv, anom, h[fit], h[val], clim),
                   "gbm": gbm(Zf, Zv, anom, h[fit], h[val], clim)}
        for name, p in members.items():
            p[h[val] == 0] = ridge[h[val] == 0]
            np.save(os.path.join(PRED, f"{name}_s0_{fold}.npy"), p)
        S[fold] = dict(members=members, ridge=ridge, nets=nets, blend=rw * ridge + (1 - rw) * nets,
                       y=Y[val], t=t[val], clim=clim)
    keep = lambda f: data.hour(S[f]["t"]) % 3 == 0
    ratio = lambda p, f: data.rmse(p[keep(f)], S[f]["y"][keep(f)]) / data.rmse(S[f]["clim"][data.hour(S[f]["t"])][keep(f)], S[f]["y"][keep(f)])
    grid = np.linspace(0, 0.5, 11)
    for f in S:
        print(f"{f}: blend {1 - ratio(S[f]['blend'], f).mean():.4f} ratio {ratio(S[f]['blend'], f).round(3)}")
    for name in ["ridgeuv", "knn", "gbm"]:
        for f, g in (("jun1", "jun2"), ("jun2", "jun1")):
            A, B = S[f], S[g]
            e, eb = (A["members"][name] - A["y"])[keep(f)], (A["blend"] - A["y"])[keep(f)]
            corr = (e * eb).mean((0, 1, 2)) / np.sqrt((e ** 2).mean((0, 1, 2)) * (eb ** 2).mean((0, 1, 2)))
            if name == "ridgeuv":                          # replaces the ridge inside the blend
                new_a, new_b = rw * A["members"][name] + (1 - rw) * A["nets"], rw * B["members"][name] + (1 - rw) * B["nets"]
                wbest = "replace"
            else:                                          # weight per variable chosen on fold f, applied to fold g
                R = np.array([ratio((1 - a) * A["blend"] + a * A["members"][name], f) for a in grid])
                wbest = grid[R.argmin(0)]
                new_a, new_b = (1 - wbest) * A["blend"] + wbest * A["members"][name], (1 - wbest) * B["blend"] + wbest * B["members"][name]
            r = data.paired_bootstrap(new_b, B["blend"], B["y"], B["t"], B["clim"])
            print(f"{name:8s} alone on {f} {1 - ratio(A['members'][name], f).mean():.4f} err-corr with blend {corr.round(2)} | "
                  f"weight from {f} {wbest} -> {g} delta {r['delta']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] P {r['p_better']:.2f}")


if __name__ == "__main__":
    main()
