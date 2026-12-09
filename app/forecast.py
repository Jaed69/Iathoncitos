"""End to end: Open-Meteo GFS -> the Kaggle model (models/) -> 3-km fields -> per-place reports.

    from app import forecast
    run = forecast.run()                                            # live, next ~48 h
    run = forecast.run(start_date="2024-07-09", end_date="2024-07-11")  # replay of past dates
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta

import numpy as np

from downscaling import ensemble

from . import alerts, indices, places, rain
from .gfs_forecast import get_gfs_forecast

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
MODELS = os.path.join(ROOT, "models")
UTC_OFFSET = -5                       # Peru, no daylight saving
NIGHT = (18, 9)                       # local 18:00 -> 09:00 next day
DAY = (6, 18)                         # local 06:00 -> 18:00
DAYS_ES = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
MONTHS_ES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
             "septiembre", "octubre", "noviembre", "diciembre"]

_MODEL = None


def model():
    global _MODEL
    if _MODEL is None:
        _MODEL = ensemble.load(MODELS)
    return _MODEL


def fetch_gfs(start_date=None, end_date=None, hours=48, cache_path=None):
    """GFS 17x13 frames from Open-Meteo. Live: 4 past hours so every hour has its t-4..t+4 window."""
    if start_date:
        return get_gfs_forecast(start_date=start_date, end_date=end_date)
    return get_gfs_forecast(forecast_hours=hours + 4, past_hours=4, cache_path=cache_path)


def downscale(X, times) -> np.ndarray:
    """(n, 70, 35, 4) RH, T (K), U, V with the same weights as the Kaggle submission."""
    return ensemble.predict(model(), X, times)


def bridge_restart_hour(pred: np.ndarray, times) -> np.ndarray:
    """Replace each 00 UTC frame by the mean of 23 and 01 UTC.

    The reference the model learned restarts from the GFS at 00 UTC, so that hour jumps away from its
    neighbours (about 5 K for one hour). A farmer needs a continuous night: left as is, the jump would
    bring the frost onset forward to 19:00 local. Frames without both hourly neighbours stay as they are.
    """
    stamp = [datetime.strptime(str(t), "%Y%m%d%H") for t in times]
    out = pred.copy()
    hour = timedelta(hours=1)
    for k in range(1, len(stamp) - 1):
        if stamp[k].hour == 0 and stamp[k] - stamp[k - 1] == hour and stamp[k + 1] - stamp[k] == hour:
            out[k] = (pred[k - 1] + pred[k + 1]) / 2
    return out


def local_times(times) -> list[datetime]:
    return [datetime.strptime(t, "%Y%m%d%H") + timedelta(hours=UTC_OFFSET) for t in times]


def fields(pred: np.ndarray, rain24: np.ndarray | None = None) -> dict:
    """Model fields in product units. `rain24` (mm, outside the model) only wets the fire index."""
    t = indices.kelvin_to_celsius(pred[..., 1])
    rh = np.clip(pred[..., 0], 0, 100)
    w = indices.wind_speed(pred[..., 2], pred[..., 3])
    ffwi = indices.fosberg(t, rh, w)
    out = {"t": t, "rh": rh, "wind": w, "ffwi": ffwi, "wind_chill": indices.wind_chill(t, w)}
    if rain24 is not None:
        out.update(ffwi=ffwi * indices.rain_damping(rain24), rain24=rain24)
    return out


def fetch_rain(times, static, start_date=None, end_date=None, hours=48) -> np.ndarray | None:
    """Rain of the previous 24 hours per pixel, or None when Open-Meteo fails: the forecast still
    publishes, with the burn danger computed as if the ground were dry."""
    try:
        return rain.rain24(times, static, start_date, end_date, hours)
    except Exception as err:                    # the rain layer is optional by design
        print("rain layer unavailable:", repr(err)[:200])
        return None


def label(d: datetime) -> str:
    return f"{DAYS_ES[d.weekday()]} {d.day} de {MONTHS_ES[d.month - 1]}"


def windows(local: list[datetime]):
    """Night and day windows fully (or mostly) covered by the forecast hours."""
    days = sorted({t.date() for t in local})
    nights, daylight = [], []
    for d in days:
        n = [k for k, t in enumerate(local)
             if (t.date() == d and t.hour >= NIGHT[0]) or
                (t.date() == d + timedelta(days=1) and t.hour <= NIGHT[1])]
        if len(n) >= 12:
            nights.append((d, n))
        h = [k for k, t in enumerate(local) if t.date() == d and DAY[0] <= t.hour <= DAY[1]]
        if len(h) >= 9:
            daylight.append((d, h))
    return nights, daylight


def place_reports(f: dict, local: list[datetime], static: dict, sigma: float) -> list[dict]:
    nights, daylight = windows(local)
    out = []
    for p in places.locate(static):
        i, j = p["pixel"]
        rep = {k: p[k] for k in ("name", "province", "lat", "lon", "kind", "alt")}
        rep["nights"], rep["days"] = [], []
        for d, idx in nights:
            tl = [local[k] for k in idx]
            here = alerts.frost_summary(tl, f["t"][idx, i, j], sigma)
            bands = []
            for b in p["bands"]:
                px = np.array(b["pixels"])
                series = f["t"][idx][:, px[:, 0], px[:, 1]].mean(1)
                bands.append({"band": b["band"], **alerts.frost_summary(tl, series, sigma)})
            worst = max(bands, key=lambda b: (b["tier"], -b["tmin"])) if bands else None
            night = {"date": d.isoformat(), "label": label(datetime.combine(d, datetime.min.time())),
                     "here": here, "bands": bands}
            use, band = (worst, worst["band"]) if worst and worst["tier"] > here["tier"] else (here, None)
            night["message"] = alerts.frost_message(rep["name"], night["label"], use, band)
            night["tier"] = use["tier"]
            rep["nights"].append(night)
        for d, idx in daylight:
            tl = [local[k] for k in idx]
            r24 = f["rain24"][idx, i, j] if "rain24" in f else None
            s = alerts.burn_summary(tl, f["t"][idx, i, j], f["rh"][idx, i, j], f["wind"][idx, i, j], r24)
            day = {"date": d.isoformat(), "label": label(datetime.combine(d, datetime.min.time())),
                   **s, "hours": [alerts.hhmm(t) for t in tl],
                   "wind_chill_min": round(float(f["wind_chill"][idx, i, j].min()), 1)}
            day["message"] = alerts.burn_message(rep["name"], day["label"], s)
            rep["days"].append(day)
        out.append(rep)
    return out


def run(start_date=None, end_date=None, hours=48, sigma=1.5, cache_path=None) -> dict:
    X, times = fetch_gfs(start_date, end_date, hours, cache_path)
    pred = bridge_restart_hour(downscale(X, times), times)
    if not start_date:                         # drop the past hours used only as context
        now = datetime.utcnow().strftime("%Y%m%d%H")
        keep = np.array([t >= now for t in times])
        if keep.sum() >= 24:
            pred, times = pred[keep], times[keep]
    st = model()["static"]
    f = fields(pred, fetch_rain(times, st, start_date, end_date, hours))
    local = local_times(times)
    return {"times": list(times), "local": local, "fields": f, "static": st,
            "places": place_reports(f, local, st, sigma)}
