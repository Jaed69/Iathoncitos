"""E04: kernel ridge variants (frame sets, lead-time-aware kernel, per-variable lambda).

Model: Y_anom = sum_j alpha_j * K(x, x_j) with K = K_lin(x, x') * L(h, h'), where L makes the
linear map depend smoothly on the WRF lead hour while shrinking towards one pooled map:
    L(h, h') = a + (1 - a) * exp(-(h - h')^2 / (2 s^2))
a = 1 is the plain pooled ridge. Run: python -m train.experiments.e04_kernel
"""
import itertools
import sys

import numpy as np
import torch

from downscaling import data, linear

DEV = "cuda"
T64 = lambda a: torch.as_tensor(a, dtype=torch.float64, device=DEV)


def frames(X, t, lags=(), day_hours=()):
    """(n, F, 17, 13, 4): relative lags plus absolute UTC hours of the same day."""
    parts = []
    if lags:
        parts.append(data.windows(X, t, lags))
    for hh in day_hours:
        parts.append(X[data.same_day_frame(t, hh)][:, None])
    return np.concatenate(parts, 1)


def gram(Wf, Wv, tf, tv):
    """Linear kernels between standardised window anomalies (fit statistics only)."""
    hf, hv = data.hour(tf), data.hour(tv)
    xclim = data.climatology(Wf, tf)
    sd = (Wf - xclim[hf]).std(axis=(0, 1, 2, 3))
    A = torch.tensor(((Wf - xclim[hf]) / sd).reshape(len(Wf), -1), device=DEV)
    B = torch.tensor(((Wv - xclim[hv]) / sd).reshape(len(Wv), -1), device=DEV)
    mx = A.mean(0)
    A, B = A - mx, B - mx
    return (A @ A.T).double(), (B @ A.T).double()


def lead_kernel(h1, h2, a, s):
    d = (T64(h1)[:, None] - T64(h2)[None, :]) ** 2
    return a + (1 - a) * torch.exp(-d / (2 * s * s))


def solve_predict(Kff, Kvf, Ya, lams):
    """Eigen-solve once, predict for several lambdas. Ya: (n, outputs) centred anomalies."""
    evals, Q = torch.linalg.eigh(Kff)
    QtY = Q.T @ Ya
    KQ = Kvf @ Q
    return {lam: (KQ / (evals + lam)) @ QtY for lam in lams}


def main():
    d = data.load()
    X, Y, t = d["Xtr"], d["Ytr"], d["ttr"]
    h = data.hour(t)
    Xi = data.interp(X, d["static"])
    folds = data.folds(t)
    sets = {
        "w5": dict(lags=(2, 1, 0, -1, -2)),
        "w9": dict(lags=(4, 3, 2, 1, 0, -1, -2, -3, -4)),
        "w5+d4": dict(lags=(2, 1, 0, -1, -2), day_hours=(0, 6, 12, 18)),
        "w5+d8": dict(lags=(2, 1, 0, -1, -2), day_hours=(0, 3, 6, 9, 12, 15, 18, 21)),
        "day24": dict(day_hours=tuple(range(24))),
    }
    which = sys.argv[1:] or list(sets)
    lams = (1e3, 3e3, 1e4, 3e4, 1e5)
    leads = [(1.0, 1.0)] + list(itertools.product((0.0, 0.3, 0.6), (1.5, 3.0, 6.0)))
    for sname in which:
        W = frames(X, t, **sets[sname])
        res = {}                                           # (a, s, lam) -> list over folds of ratio (4,)
        for name, fit, val in folds:
            Kff, Kvf = gram(W[fit], W[val], t[fit], t[val])
            clim = data.climatology(Y[fit], t[fit])
            Ya = T64((Y[fit] - clim[h[fit]]).reshape(fit.sum(), -1))
            my = Ya.mean(0)
            ols = linear.predict_pixel_ols(linear.fit_pixel_ols(Xi[fit & (h == 0)], Y[fit & (h == 0)]), Xi[val & (h == 0)])
            keep = h[val] % 3 == 0
            den = data.rmse(clim[h[val]][keep], Y[val][keep])
            for a, s in leads:
                L_ff, L_vf = lead_kernel(h[fit], h[fit], a, s), lead_kernel(h[val], h[fit], a, s)
                scale = Kff.diagonal().mean()
                out = solve_predict(Kff * L_ff / scale * 4420, Kvf * L_vf / scale * 4420, Ya - my, lams)
                for lam, P in out.items():
                    pred = (P + my).float().cpu().numpy().reshape(-1, 70, 35, 4) + clim[h[val]]
                    pred[h[val] == 0] = ols
                    res.setdefault((a, s, lam), []).append(data.rmse(pred[keep], Y[val][keep]) / den)
            del Kff, Kvf
            torch.cuda.empty_cache()
        rows = sorted(((1 - np.mean(v), k, np.mean(v, 0), 1 - np.mean(v, 1)) for k, v in res.items()), reverse=True)
        print(f"== {sname}: {W.shape[1]} frames")
        for sc, k, ratio, per_fold in rows[:6]:
            print(f"  a={k[0]:.1f} s={k[1]:.1f} lam={k[2]:g}: mean {sc:.4f} folds {per_fold.round(4)} ratio {ratio.round(3)}")
        pooled = max(r for r in rows if r[1][0] == 1.0)
        print(f"  pooled best: lam={pooled[1][2]:g} mean {pooled[0]:.4f} folds {pooled[3].round(4)}")
        best_var = [min(res, key=lambda k: np.mean(res[k], 0)[v]) for v in range(4)]
        ratio_var = [np.mean(res[k], 0)[v] for v, k in enumerate(best_var)]
        print(f"  per-variable best: {dict(zip(data.VARS, best_var))} -> mean {1 - np.mean(ratio_var):.4f}", flush=True)


if __name__ == "__main__":
    main()
