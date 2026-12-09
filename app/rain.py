"""Rain around the model: GFS precipitation from Open-Meteo, used only to wet the burn danger.

The Kaggle model predicts humidity, temperature and wind, not rain, so the Fosberg index cannot
know that the grass is wet. This layer sits outside the model: it downloads the hourly GFS
precipitation on the same 17x13 grid, sums the 24 hours that end at each forecast hour and
interpolates that sum onto the 3-km pixels. `indices.rain_damping` turns it into a factor.

    r24 = rain.rain24(times, static)                 # (hours, 70, 35) mm, live forecast
    r24 = rain.rain24(times, static, "2026-08-09", "2026-08-11")   # replay of past dates
"""
from __future__ import annotations

import time
from datetime import datetime, timedelta

import numpy as np
import requests

from .gfs_forecast import API, API_HIST, LATS, LONS

WINDOW_H = 24


def _get(url: str, params: dict, retries: int = 4) -> list[dict]:
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=60)
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError):
            time.sleep(10 * (attempt + 1))     # slow or dropped connection: retry
            continue
        if r.status_code == 200:
            js = r.json()
            return js if isinstance(js, list) else [js]
        if r.status_code == 429:               # API rate limit: wait and retry
            time.sleep(30 * (attempt + 1))
            continue
        r.raise_for_status()
    raise RuntimeError("Open-Meteo did not answer the rain request")


def fetch(start_date=None, end_date=None, hours: int = 48, chunk: int = 50):
    """Hourly GFS precipitation (mm in the hour that ends at each time) on the 17x13 grid.

    Returns (rain (H, 17, 13), times 'YYYYMMDDHH' UTC). It starts one day before the forecast so
    the first forecast hour already has its 24 hours of history."""
    la, lo = np.meshgrid(LATS, LONS, indexing="ij")
    pts = list(zip(la.ravel().tolist(), lo.ravel().tolist()))
    base = {"hourly": "precipitation", "models": "gfs_global", "timezone": "GMT"}
    if start_date:
        before = (datetime.strptime(start_date, "%Y-%m-%d") - timedelta(days=1)).strftime("%Y-%m-%d")
        url, base = API_HIST, {**base, "start_date": before, "end_date": end_date or start_date}
    else:
        url, base = API, {**base, "past_hours": WINDOW_H + 4, "forecast_hours": hours + 4}
    series, times = [], None
    for k in range(0, len(pts), chunk):
        sub = pts[k:k + chunk]
        js = _get(url, {**base, "latitude": ",".join(str(a) for a, _ in sub),
                        "longitude": ",".join(str(b) for _, b in sub)})
        if start_date and k + chunk < len(pts):
            time.sleep(5)
        for j in js:
            times = j["hourly"]["time"]
            series.append(np.array(j["hourly"]["precipitation"], dtype=float))
    grid = np.nan_to_num(np.stack(series, axis=1)).reshape(len(times), len(LATS), len(LONS))
    return grid, [s.replace("-", "").replace("T", "")[:10] for s in times]


def accumulate(hourly: np.ndarray, rtimes, times, window: int = WINDOW_H) -> np.ndarray:
    """Rain summed over the `window` hours that end at each of `times` (hours without data add 0)."""
    at = {t: k for k, t in enumerate(rtimes)}
    out = np.zeros((len(times),) + hourly.shape[1:])
    for n, t in enumerate(times):
        end = datetime.strptime(str(t), "%Y%m%d%H")
        keys = [(end - timedelta(hours=h)).strftime("%Y%m%d%H") for h in range(window)]
        idx = [at[k] for k in keys if k in at]
        if idx:
            out[n] = hourly[idx].sum(0)
    return out


def _interp_axis(a: np.ndarray, src, dst, axis: int) -> np.ndarray:
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    order = np.argsort(src)
    a = np.take(a, order, axis=axis)
    return np.apply_along_axis(lambda v: np.interp(dst, src[order], v), axis, a)


def to_grid(coarse: np.ndarray, static: dict) -> np.ndarray:
    """Bilinear interpolation from the GFS grid (H, lat, lon) onto the model's 3-km pixels."""
    rows = _interp_axis(coarse, static["gfs_lats"], static["wrf_lats"], 1)
    return _interp_axis(rows, static["gfs_lons"], static["wrf_lons"], 2)


def rain24(times, static: dict, start_date=None, end_date=None, hours: int = 48) -> np.ndarray:
    hourly, rtimes = fetch(start_date, end_date, hours)
    return to_grid(accumulate(hourly, rtimes, times), static)
