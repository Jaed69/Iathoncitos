"""Linear baselines: multi-output ridge on the GFS window and a per-pixel OLS for hour 00.

The ridge maps the whole coarse GFS window (all cells, all frames) to every WRF
pixel at once, so each pixel sees the full synoptic context. Hour 00 UTC is the
WRF initial condition (almost the interpolated GFS), so it gets its own per-pixel
regression on the interpolated GFS.
"""
from __future__ import annotations

import numpy as np
import torch

from . import data


def _dev() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def fit_ridge(W: np.ndarray, Y: np.ndarray, times, lam: float = 1e4, target_clim=None) -> dict:
    """Ridge of Y anomalies on window anomalies. W: (n, L, 17, 13, 4), Y: (n, 70, 35, 4).

    Features: window minus its hourly climatology, divided by one std per variable.
    Target: Y minus the hourly climatology of the fit set (or `target_clim`).
    Solved in kernel form (n x n) because n << number of features.
    """
    h = data.hour(times)
    xclim = data.climatology(W, times)
    yclim = data.climatology(Y, times) if target_clim is None else target_clim
    xa = W - xclim[h]
    sdx = xa.std(axis=(0, 1, 2, 3))
    dev = _dev()
    A = torch.tensor((xa / sdx).reshape(len(W), -1), dtype=torch.float64, device=dev)
    B = torch.tensor((Y - yclim[h]).reshape(len(Y), -1), dtype=torch.float64, device=dev)
    mx, my = A.mean(0), B.mean(0)
    A, B = A - mx, B - my
    K = A @ A.T
    alpha = torch.linalg.solve(K + lam * torch.eye(len(K), dtype=torch.float64, device=dev), B)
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
    return out.reshape(len(W), 70, 35, 4) + model["yclim"][h]


def fit_pixel_ols(Xi: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Per-pixel OLS of the 4 WRF variables on the 4 interpolated GFS variables + intercept.

    Xi, Y: (n, 70, 35, 4). Returns coefficients (70, 35, 5, 4).
    """
    n = len(Xi)
    A = np.concatenate([Xi, np.ones(Xi.shape[:-1] + (1,), Xi.dtype)], -1).astype(np.float64)
    mu = A.mean(0, keepdims=True)
    mu[..., -1] = 0                                        # centre regressors, keep the intercept
    A = A - mu
    G = np.einsum("nrci,nrcj->rcij", A, A) + 1e-6 * n * np.eye(5)
    R = np.einsum("nrci,nrcv->rciv", A, Y.astype(np.float64))
    coef = np.linalg.solve(G, R)                           # (70, 35, 5, 4)
    coef[..., -1, :] -= np.einsum("rci,rciv->rcv", mu[0], coef)
    return coef.astype(np.float32)


def predict_pixel_ols(coef: np.ndarray, Xi: np.ndarray) -> np.ndarray:
    return np.einsum("nrci,rciv->nrcv", Xi, coef[..., :4, :]) + coef[..., 4, :]


def fit_linear_base(W, Xi, Y, times, lam: float = 1e4) -> dict:
    """Ridge for every hour plus the hour-00 per-pixel OLS."""
    h = data.hour(times)
    return {"ridge": fit_ridge(W, Y, times, lam), "ols00": fit_pixel_ols(Xi[h == 0], Y[h == 0])}


def predict_linear_base(model: dict, W, Xi, times) -> np.ndarray:
    h = data.hour(times)
    out = predict_ridge(model["ridge"], W, times)
    if (h == 0).any():
        out[h == 0] = predict_pixel_ols(model["ols00"], Xi[h == 0])
    return out
