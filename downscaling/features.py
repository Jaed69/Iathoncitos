"""Features derived only from the official data: terrain descriptors (DEM, grid) and GFS channels."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter

PIXEL_M = 3000.0                 # WRF grid spacing
GFS_PIXELS = 9                   # one GFS cell (~27 km) spans about 9 WRF pixels


def _z(a: np.ndarray) -> np.ndarray:
    return (a - a.mean()) / (a.std() + 1e-8)


def terrain_features(static: dict) -> tuple[np.ndarray, list[str]]:
    """Returns (features (C, 70, 35) float32, names). Row 0 = south, column 0 = west.

    - dem: elevation.
    - dzdx, dzdy: slope components towards east and north (m/m).
    - lap: Laplacian (negative on ridges/peaks, positive in valleys).
    - tpi3, tpi9: elevation minus its neighbourhood mean (9 km and 27 km windows).
    - dz_gfs: elevation minus the DEM smoothed to the GFS cell size, a proxy of the
      height error of the coarse model at each pixel (drives the lapse-rate bias).
    - lat, lon: position.
    """
    dem = static["dem"].astype(np.float64)
    dzdy, dzdx = np.gradient(dem, PIXEL_M)                # axis 0 = south->north, axis 1 = west->east
    lap = np.gradient(dzdy, PIXEL_M, axis=0) + np.gradient(dzdx, PIXEL_M, axis=1)
    smooth = lambda k: uniform_filter(dem, size=k, mode="nearest")
    lat, lon = np.meshgrid(static["wrf_lats"], static["wrf_lons"], indexing="ij")
    feats = {
        "dem": dem, "dzdx": dzdx, "dzdy": dzdy, "lap": lap,
        "tpi3": dem - smooth(3), "tpi9": dem - smooth(GFS_PIXELS),
        "dz_gfs": dem - smooth(2 * GFS_PIXELS + 1),
        "lat": lat, "lon": lon,
    }
    names = list(feats)
    return np.stack([_z(feats[k]) for k in names]).astype(np.float32), names


def slope_vectors(static: dict) -> np.ndarray:
    """(2, 70, 35) unstandardised slope (dz/dx east, dz/dy north), scaled to O(1)."""
    dem = static["dem"].astype(np.float64)
    dzdy, dzdx = np.gradient(dem, PIXEL_M)
    return (np.stack([dzdx, dzdy]) / 0.1).astype(np.float32)


T_REF = 288.0                    # K, centre of the GFS 2 m temperature (keeps T * wind well scaled)
CALM_SPEED = 3.0                 # m/s, e-folding speed of the calm index
N_WIND = 9                       # channels added by `wind_channels`


def rolling_stats(A: np.ndarray, times, half: int = 12) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Minimum, maximum and mean of A over the frames within +-`half` hours of each time.

    Uses whatever frames exist in the window, so gaps and the ends of a sequence never fail.
    """
    ts = pd.to_datetime(np.asarray(times), format="%Y%m%d%H")
    hrs = ((ts - ts.min()) / pd.Timedelta(hours=1)).to_numpy().astype(np.int64)
    mn, mx, me = np.empty_like(A), np.empty_like(A), np.empty_like(A)
    for i, k in enumerate(hrs):
        w = A[np.abs(hrs - k) <= half]
        mn[i], mx[i], me[i] = w.min(0), w.max(0), w.mean(0)
    return mn, mx, me


def wind_channels(X: np.ndarray, times) -> np.ndarray:
    """Append nonlinear wind predictors to the GFS fields: (n, 17, 13, 4) -> (n, 17, 13, 4 + N_WIND).

    GFS does not resolve the mountain wind, and the WRF response to the large-scale flow is not
    linear in U and V. Added channels: speed, speed * (U, V) (drag-like terms), (T - T_REF) * (U, V),
    the diurnal temperature range of the surrounding 24 h (a proxy of clear, stable conditions),
    range * (U, V) and the calm index exp(-speed / CALM_SPEED) (decoupled drainage flows).
    """
    u, v = X[..., 2], X[..., 3]
    s = np.hypot(u, v)
    ta = X[..., 1] - T_REF
    mn, mx, _ = rolling_stats(X[..., 1], times)
    dtr = mx - mn
    extra = [s, s * u, s * v, ta * u, ta * v, dtr, dtr * u, dtr * v, np.exp(-s / CALM_SPEED)]
    return np.concatenate([X, np.stack(extra, -1)], -1).astype(np.float32)


def day_context(X: np.ndarray, times) -> np.ndarray:
    """(n, 3, ...) minimum, maximum and mean of the surrounding 24 h: the state of the whole WRF run."""
    return np.stack(rolling_stats(X, times), 1)
