"""Linear baselines: multi-output ridge on the GFS window and a per-pixel OLS for hour 00.

The ridge maps the whole coarse GFS window (all cells, all frames) to every WRF
pixel at once, so each pixel sees the full synoptic context. Hour 00 UTC is the
WRF initial condition (almost the interpolated GFS), so it gets its own per-pixel
regression on the interpolated GFS.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from . import data


def _dev() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def recency_weights(times, tau_days: float | None) -> np.ndarray:
    """Sample weights exp(-age / tau), normalised to mean 1. The newest sample has age 0.

    The WRF-GFS relation drifts with the season, so recent hours describe the test
    period better than old ones. tau_days=None gives uniform weights.
    """
    if tau_days is None:
        return np.ones(len(times))
    ts = pd.to_datetime(np.asarray(times), format="%Y%m%d%H")
    age = np.asarray((ts.max() - ts) / pd.Timedelta(days=1), dtype=np.float64)
    w = np.exp(-age / tau_days)
    return w / w.mean()


def _wclim(A: np.ndarray, times, w: np.ndarray) -> np.ndarray:
    h = data.hour(times)
    return np.stack([np.average(A[h == k], axis=0, weights=w[h == k]) for k in range(24)]).astype(np.float32)


def fit_ridge(W: np.ndarray, Y: np.ndarray, times, lam: float = 1e4, weights=None) -> dict:
    """Weighted ridge of Y anomalies on window anomalies. W: (n, L, 17, 13, 4), Y: (n, 70, 35, 4).

    Features: window minus its hourly climatology, divided by one std per variable.
    Target: Y minus its hourly climatology. Climatologies and means use the sample weights.
    Solved in dual form, alpha = (K + lam * diag(1 / w))^-1 y, because n << number of features.
    """
    w = np.ones(len(W)) if weights is None else np.asarray(weights, np.float64) / np.mean(weights)
    h = data.hour(times)
    xclim, yclim = _wclim(W, times, w), _wclim(Y, times, w)
    xa = W - xclim[h]
    sdx = np.sqrt(np.average(xa ** 2, axis=0, weights=w).mean((0, 1, 2))).astype(np.float32)
    dev = _dev()
    wt = torch.tensor(w, dtype=torch.float64, device=dev)
    A = torch.tensor((xa / sdx).reshape(len(W), -1), dtype=torch.float64, device=dev)
    B = torch.tensor((Y - yclim[h]).reshape(len(Y), -1), dtype=torch.float64, device=dev)
    mx, my = (A * wt[:, None]).sum(0) / wt.sum(), (B * wt[:, None]).sum(0) / wt.sum()
    A, B = A - mx, B - my
    alpha = torch.linalg.solve(A @ A.T + lam * torch.diag(1 / wt), B)
    coef = (A.T @ alpha).float().cpu().numpy()            # (features, outputs)
    return {
        "xclim": xclim, "yclim": yclim, "sdx": sdx,
        "mx": mx.float().cpu().numpy(), "my": my.float().cpu().numpy(), "coef": coef,
    }


def predict_ridge(model: dict, W: np.ndarray, times) -> np.ndarray:
    h = data.hour(times)
    A = ((W - model["xclim"][h]) / model["sdx"]).reshape(len(W), -1) - model["mx"]
    dev = _dev()
    out = torch.tensor(A, device=dev) @ torch.tensor(model["coef"], device=dev)
    out = out.cpu().numpy() + model["my"]
    return out.reshape(len(W), 70, 35, -1) + model["yclim"][h]


def fit_pixel_ols(Xi: np.ndarray, Y: np.ndarray, weights=None) -> np.ndarray:
    """Per-pixel OLS of the 4 WRF variables on the 4 interpolated GFS variables + intercept.

    Xi, Y: (n, 70, 35, 4). Returns coefficients (70, 35, 5, 4). Optional sample `weights` (mean 1 after
    normalising); None keeps the plain least squares.
    """
    n = len(Xi)
    A = np.concatenate([Xi, np.ones(Xi.shape[:-1] + (1,), Xi.dtype)], -1).astype(np.float64)
    if weights is None:
        mu = A.mean(0, keepdims=True)
        w = np.ones(n)
    else:
        w = np.asarray(weights, np.float64) / np.mean(weights)
        mu = np.einsum("n,nrci->rci", w, A)[None] / n
    mu[..., -1] = 0                                        # centre regressors, keep the intercept
    A = A - mu
    G = np.einsum("nrci,nrcj->rcij", A, A * w[:, None, None, None]) + 1e-6 * n * np.eye(5)
    R = np.einsum("nrci,nrcv->rciv", A * w[:, None, None, None], Y.astype(np.float64))
    coef = np.linalg.solve(G, R)                           # (70, 35, 5, 4)
    coef[..., -1, :] -= np.einsum("rci,rciv->rcv", mu[0], coef)
    return coef.astype(np.float32)


def predict_pixel_ols(coef: np.ndarray, Xi: np.ndarray) -> np.ndarray:
    return np.einsum("nrci,rciv->nrcv", Xi, coef[..., :4, :]) + coef[..., 4, :]


def fit_linear_base(W, Xi, Y, times, lam: float = 1e4, tau_days: float | None = None) -> dict:
    """Ridge for every hour (optionally recency-weighted) plus the hour-00 per-pixel OLS."""
    h = data.hour(times)
    return {"ridge": fit_ridge(W, Y, times, lam, recency_weights(times, tau_days)),
            "ols00": fit_pixel_ols(Xi[h == 0], Y[h == 0])}


def predict_linear_base(model: dict, W, Xi, times) -> np.ndarray:
    h = data.hour(times)
    out = predict_ridge(model["ridge"], W, times)
    if (h == 0).any():
        out[h == 0] = predict_pixel_ols(model["ols00"], Xi[h == 0])
    return out


def fit_local_base(Xi, Y, times, tau_days: float | None = None, clim_days: float | None = None) -> dict:
    """Climatology + per-pixel OLS of the Y anomaly on the interpolated-GFS anomaly (4 variables).

    Only 5 coefficients per pixel and variable, so it barely over-fits and it follows the GFS level
    linearly (a colder or drier month shifts the prediction the same way). Hour 00 has its own OLS.

    Both options are off by default (the plain fit above). `tau_days` weights climatologies and the OLS by
    exp(-age / tau) (hour 00 stays unweighted). `clim_days` takes the climatologies from the last
    `clim_days` days of the block only; the OLS still uses every sample.
    """
    h = data.hour(times)
    if tau_days is None and clim_days is None:
        xclim, yclim, w = data.climatology(Xi, times), data.climatology(Y, times), None
    elif clim_days is not None:
        ts = pd.to_datetime(np.asarray(times), format="%Y%m%d%H")
        last = np.asarray(ts > ts.max() - pd.Timedelta(days=clim_days))
        xclim, yclim = data.climatology(Xi[last], np.asarray(times)[last]), data.climatology(Y[last], np.asarray(times)[last])
        w = None
    else:
        w = recency_weights(times, tau_days)
        xclim, yclim = _wclim(Xi, times, w), _wclim(Y, times, w)
    return {"xclim": xclim, "yclim": yclim, "coef": fit_pixel_ols(Xi - xclim[h], Y - yclim[h], w),
            "ols00": fit_pixel_ols(Xi[h == 0], Y[h == 0])}


def predict_local_base(model: dict, Xi, times) -> np.ndarray:
    h = data.hour(times)
    out = predict_pixel_ols(model["coef"], Xi - model["xclim"][h]) + model["yclim"][h]
    if (h == 0).any():
        out[h == 0] = predict_pixel_ols(model["ols00"], Xi[h == 0])
    return out
