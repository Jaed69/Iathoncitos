"""Data loading, windows, climatology, temporal folds and the official metric.

Conventions (official competition data):
- X: (hours, 17, 13, 4) GFS, row 0 = north. Y: (hours, 70, 35, 4) WRF, row 0 = south.
- Variables in order: RH (%), T (K), U (m/s), V (m/s).
- times: 'YYYYMMDDHH' strings in UTC. WRF is re-initialised from GFS every day at
  00 UTC, so the UTC hour is also the forecast lead time of the WRF run.
- Kaggle scores only hours 00, 03, ..., 21 UTC with fixed denominators (the RMSE of the
  hourly climatology of the whole training set on the full test period):
  score = 1 - (RMSE_RH / 25.360 + RMSE_T / 2.0652 + RMSE_U / 2.6776 + RMSE_V / 2.0876) / 4.
  The public leaderboard uses ~30 % of the test days, the private one the other ~70 %.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

VARS = ["RH", "T", "U", "V"]
SCORED_EVERY = 3


def find(name: str) -> str:
    """Locate a data file on Kaggle, in the repo data/ folder or in the cwd."""
    here = os.path.dirname(os.path.abspath(__file__))
    patterns = [
        f"/kaggle/input/**/{name}",
        os.path.join(here, "..", "data", "**", name),
        f"../data/**/{name}",
        f"data/**/{name}",
        f"**/{name}",
    ]
    for pattern in patterns:
        hits = glob.glob(pattern, recursive=True)
        if hits:
            return hits[0]
    raise FileNotFoundError(name)


def load() -> dict:
    tr, te, st = np.load(find("train.npz")), np.load(find("test.npz")), np.load(find("static.npz"))
    return {
        "Xtr": tr["X"].astype(np.float32),
        "Ytr": tr["Y"].astype(np.float32),
        "ttr": tr["times"].astype(str),
        "Xte": te["X"].astype(np.float32),
        "tte": te["times"].astype(str),
        "static": {k: st[k] for k in st.files if k != "vars"},
    }


def hour(times) -> np.ndarray:
    return np.array([int(k[-2:]) for k in times])


def day_index(times) -> np.ndarray:
    """Integer id of the UTC day (one WRF run per day)."""
    days = np.array([k[:8] for k in times])
    return np.unique(days, return_inverse=True)[1]


def climatology(A: np.ndarray, times) -> np.ndarray:
    """Mean per UTC hour: (24, ...) from an array whose first axis is time."""
    h = hour(times)
    return np.stack([A[h == k].mean(0) for k in range(24)])


def windows(X: np.ndarray, times, lags=(2, 1, 0, -1, -2)) -> np.ndarray:
    """Stack frames t-lag for each lag (negative lag = future hour).

    A missing hour is replaced by the nearest available frame on the same side
    of t (falling back to t itself), so the output never has holes.
    Returns (n, len(lags), *X.shape[1:]).
    """
    ts = pd.to_datetime(np.asarray(times), format="%Y%m%d%H")
    pos = {k: i for i, k in enumerate(ts)}
    out = np.empty((len(X), len(lags)) + X.shape[1:], np.float32)
    for i, k in enumerate(ts):
        for j, lag in enumerate(lags):
            idx = i
            step = 1 if lag > 0 else -1
            for near in range(lag, 0, -step):          # lag, lag∓1, ..., ±1
                hit = pos.get(k - pd.Timedelta(hours=near))
                if hit is not None:
                    idx = hit
                    break
            out[i, j] = X[idx]
    return out


def same_day_frame(times, at_hour: int = 0) -> np.ndarray:
    """Index of the frame at `at_hour` UTC of the same day (self if missing)."""
    pos = {k: i for i, k in enumerate(times)}
    return np.array([pos.get(k[:8] + f"{at_hour:02d}", i) for i, k in enumerate(times)])


def wrf_in_gfs_grid(static: dict) -> np.ndarray:
    """(70, 35, 2) sampling grid (x, y in [-1, 1]) of WRF pixels inside the GFS grid."""
    glat, glon = static["gfs_lats"], static["gfs_lons"]
    lat, lon = np.meshgrid(static["wrf_lats"], static["wrf_lons"], indexing="ij")
    gy = (lat - glat[0]) / (glat[-1] - glat[0]) * 2 - 1
    gx = (lon - glon[0]) / (glon[-1] - glon[0]) * 2 - 1
    return np.stack([gx, gy], -1).astype(np.float32)


def interp(X: np.ndarray, static: dict, device: str = "cpu", mode: str = "bilinear") -> np.ndarray:
    """Interpolate GFS fields (..., 17, 13, C) to the WRF grid (..., 70, 35, C)."""
    lead = X.shape[:-3]
    flat = X.reshape((-1,) + X.shape[-3:])
    grid = torch.tensor(wrf_in_gfs_grid(static), device=device)[None]
    out = []
    for s in range(0, len(flat), 512):
        x = torch.tensor(flat[s:s + 512], device=device).permute(0, 3, 1, 2)
        y = F.grid_sample(x, grid.expand(len(x), -1, -1, -1), mode=mode, align_corners=True)
        out.append(y.permute(0, 2, 3, 1).cpu().numpy())
    return np.concatenate(out).reshape(lead + (70, 35, X.shape[-1]))


def folds(times) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Forward-chaining temporal folds: (name, fit_mask, val_mask).

    Each validation block lies strictly after its fit block, mimicking the
    Feb-Jun -> Jul-Aug extrapolation of the competition. Never use a random split.
    """
    t = np.asarray(times)
    spec = [
        ("may", "2024050100", "2024060100"),
        ("jun1", "2024060100", "2024061600"),
        ("jun2", "2024061600", "2024070100"),
    ]
    return [(name, t < a, (t >= a) & (t < b)) for name, a, b in spec]


def rmse(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    return np.sqrt(((pred - true) ** 2).mean(axis=(0, 1, 2)))


def score(pred, true, times, clim, scored_only: bool = True) -> tuple[float, np.ndarray, np.ndarray]:
    """Official metric: 1 - mean_v(RMSE_v / RMSE_climatology_v). Higher is better.

    `clim` is the (24, 70, 35, 4) hourly climatology of the fit set, as Kaggle
    uses the climatology of the training data. Returns (score, rmse, denominators).
    """
    h = hour(times)
    keep = (h % SCORED_EVERY == 0) if scored_only else np.ones(len(h), bool)
    num = rmse(pred[keep], true[keep])
    den = rmse(clim[h[keep]], true[keep])
    return float(1 - (num / den).mean()), num, den


def paired_bootstrap(pred_a, pred_b, true, times, clim, n: int = 2000, seed: int = 0) -> dict:
    """Day-block bootstrap of score(a) - score(b) on the same validation hours.

    Errors of consecutive hours are strongly correlated, so whole UTC days are resampled. Both
    models are scored on the same resampled days, which removes the day-to-day noise they share:
    a difference far below the fold-to-fold spread (~0.02) can still be told from zero.
    Returns the observed difference, its 90 % interval and the share of resamples where a wins.
    """
    h = hour(times)
    keep = h % SCORED_EVERY == 0
    day = day_index(np.asarray(times)[keep])
    y = true[keep]
    sse = lambda p: np.stack([((p[day == q] - y[day == q]) ** 2).sum((0, 1, 2)) for q in np.unique(day)])
    a, b, c = sse(pred_a[keep]), sse(pred_b[keep]), sse(clim[h[keep]])      # (days, 4)
    diff = lambda i: float((np.sqrt(b[i].sum(0) / c[i].sum(0)) - np.sqrt(a[i].sum(0) / c[i].sum(0))).mean())
    rng = np.random.default_rng(seed)
    days = len(a)
    boot = np.array([diff(rng.integers(0, days, days)) for _ in range(n)])
    lo, hi = np.quantile(boot, [0.05, 0.95])
    return {"delta": diff(np.arange(days)), "lo": float(lo), "hi": float(hi), "p_better": float((boot > 0).mean())}
