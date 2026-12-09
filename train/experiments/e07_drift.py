"""E07: seasonal drift. Residual persistence across days, recency-weighted ridge and
slow-state features (trailing/centred means of the GFS fields).

Run: python -m train.experiments.e07_drift
"""
import numpy as np
import pandas as pd
import torch

from downscaling import data, linear

DEV = "cuda"
T64 = lambda a: torch.as_tensor(a, dtype=torch.float64, device=DEV)
LAGS = (2, 1, 0, -1, -2)


def running_mean(X, times, hours, offset=0):
    """Mean of the available frames in (t + offset - hours, t + offset]. offset > 0 looks ahead."""
    ts = pd.to_datetime(np.asarray(times), format="%Y%m%d%H")
    k = ((ts - ts[0]) / pd.Timedelta(hours=1)).astype(int).to_numpy()
    n = k[-1] + 1
    cs = np.zeros((n + 1,) + X.shape[1:], np.float64)
    cnt = np.zeros(n + 1)
    full = np.zeros((n,) + X.shape[1:], np.float64)
    full[k] = X
    has = np.zeros(n)
    has[k] = 1
    cs[1:], cnt[1:] = np.cumsum(full, 0), np.cumsum(has)
    hi = np.clip(k + offset + 1, 1, n)
    lo = np.clip(k + offset + 1 - hours, 0, n - 1)
    c = np.maximum(cnt[hi] - cnt[lo], 1)
    out = (cs[hi] - cs[lo]) / c.reshape((-1,) + (1,) * (X.ndim - 1))
    return out.astype(np.float32)


def wclim(A, times, w):
    h = data.hour(times)
    return np.stack([np.average(A[h == k], axis=0, weights=w[h == k]) for k in range(24)])


def fit_predict(Wf, Yf, tf, Wv, tv, lam, w=None, groups=None):
    """Weighted ridge in dual form: alpha = (K + lam * W^-1)^-1 y. groups: per-frame feature scale."""
    w = np.ones(len(Wf)) if w is None else w / w.mean()
    hf, hv = data.hour(tf), data.hour(tv)
    xclim, yclim = wclim(Wf, tf, w), wclim(Yf, tf, w)
    xa, xv = Wf - xclim[hf], Wv - xclim[hv]
    sd = np.sqrt(np.average(xa ** 2, axis=0, weights=w).mean((1, 2)))           # per frame and variable
    if groups is not None:
        sd = sd / np.asarray(groups)[:, None]
    sd = sd[:, None, None, :]
    A = torch.tensor((xa / sd).reshape(len(Wf), -1), device=DEV)
    B = torch.tensor((xv / sd).reshape(len(Wv), -1), device=DEV)
    wt = T64(w)
    mx = (A.double() * wt[:, None]).sum(0) / wt.sum()
    A, B = A.double() - mx, B.double() - mx
    Ya = T64((Yf - yclim[hf]).reshape(len(Yf), -1))
    my = (Ya * wt[:, None]).sum(0) / wt.sum()
    K = A @ A.T
    scale = 4420 / A.shape[1]                              # keep lambda comparable across feature counts
    alpha = torch.linalg.solve(K * scale + lam * torch.diag(1 / wt), Ya - my)
    P = (B @ A.T * scale) @ alpha + my
    return P.float().cpu().numpy().reshape(-1, 70, 35, 4) + yclim[hv]


def main():
    d = data.load()
    X, Y, t = d["Xtr"], d["Ytr"], d["ttr"]
    h = data.hour(t)
    Xi = data.interp(X, d["static"])
    W5 = data.windows(X, t, LAGS)
    days = (pd.to_datetime(t, format="%Y%m%d%H") - pd.Timestamp("2024-02-18")) / pd.Timedelta(days=1)
    days = days.to_numpy()
    folds = data.folds(t)

    def evaluate(label, W, lam=1e4, tau=None, groups=None, show=True):
        ratios = []
        for name, fit, val in folds:
            w = None if tau is None else np.exp(-(days[fit].max() - days[fit]) / tau)
            pred = fit_predict(W[fit], Y[fit], t[fit], W[val], t[val], lam, w, groups)
            z = h[val] == 0
            f0 = fit & (h == 0)
            pred[z] = linear.predict_pixel_ols(linear.fit_pixel_ols(Xi[f0], Y[f0]), Xi[val][z])
            s, num, den = data.score(pred, Y[val], t[val], data.climatology(Y[fit], t[fit]))
            ratios.append(num / den)
        if show:
            print(f"  {label:44s} mean {1 - np.mean(ratios):.4f} folds {(1 - np.mean(ratios, 1)).round(4)} "
                  f"ratio {np.mean(ratios, 0).round(3)}", flush=True)
        return 1 - np.mean(ratios)

    print("== 1. residual persistence across days (fit < Jun 1, val = June), same UTC hour")
    fit, val = t < "2024060100", t >= "2024060100"
    res = fit_predict(W5[fit], Y[fit], t[fit], W5[val], t[val], 1e4) - Y[val]
    ts = pd.to_datetime(t[val], format="%Y%m%d%H")
    pos = {k: i for i, k in enumerate(ts)}
    for lag in (1, 2, 3, 5, 7, 10, 14):
        pp = [(i, pos[k + pd.Timedelta(days=lag)]) for i, k in enumerate(ts) if k + pd.Timedelta(days=lag) in pos]
        a = res[[i for i, _ in pp]].reshape(len(pp), -1, 4)
        b = res[[j for _, j in pp]].reshape(len(pp), -1, 4)
        corr = (a * b).sum((0, 1)) / np.sqrt((a * a).sum((0, 1)) * (b * b).sum((0, 1)))
        print(f"  lag {lag:2d} d  n={len(pp):4d}  residual corr {corr.round(2)}")
    bias = res.mean(0)
    print("  share of June residual MSE that is a constant per-pixel bias:",
          ((bias ** 2).mean((0, 1)) / (res ** 2).mean((0, 1, 2))).round(3))
    hb = np.stack([res[data.hour(t[val]) == k].mean(0) for k in range(24)])
    print("  share that is a per-hour, per-pixel bias:",
          ((hb[data.hour(t[val])] ** 2).mean((0, 1, 2)) / (res ** 2).mean((0, 1, 2))).round(3))

    print("== 2. recency-weighted ridge (weights exp(-age / tau days))")
    evaluate("w5 pooled", W5)
    for tau in (20, 40, 80):
        for lam in (3e3, 1e4):
            evaluate(f"w5 tau={tau} lam={lam:g}", W5, lam, tau)

    print("== 3. slow-state features: running means of the GFS fields")
    slow = {
        "trail24": running_mean(X, t, 24), "trail72": running_mean(X, t, 72),
        "trail168": running_mean(X, t, 168), "trail336": running_mean(X, t, 336),
        "cent24": running_mean(X, t, 24, 12), "cent72": running_mean(X, t, 72, 36),
    }
    combos = [("trail24",), ("trail72",), ("trail168",), ("trail336",), ("cent24",), ("cent72",),
              ("trail24", "trail168"), ("cent24", "trail168"), ("cent24", "trail72", "trail336")]
    for combo in combos:
        W = np.concatenate([W5] + [slow[k][:, None] for k in combo], 1)
        for g in (1.0, 3.0):
            groups = [1.0] * 5 + [g] * len(combo)
            evaluate(f"w5 + {'+'.join(combo)} (x{g:g})", W, groups=groups)
    print("== 4. best slow features with recency weights")
    W = np.concatenate([W5, slow["cent24"][:, None], slow["trail168"][:, None]], 1)
    for tau in (40, 80):
        evaluate(f"w5 + cent24 + trail168 tau={tau}", W, tau=tau, groups=[1.0] * 5 + [3.0] * 2)


if __name__ == "__main__":
    main()
