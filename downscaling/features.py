"""Static terrain descriptors derived only from the official DEM and grid coordinates."""
from __future__ import annotations

import numpy as np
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
