"""Build the data of the static site (docs/data/*.json) from the model.

    python -m app.build                      # live forecast (Open-Meteo GFS, next 48 h)
    python -m app.build --replay helada-julio-2026 2026-07-14 2026-07-16 "Heladas de julio 2026"

The site (docs/index.html) only reads these files: there is no inference server. A scheduled job
(.github/workflows/forecast.yml) re-runs the live build every 6 hours.
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone

import numpy as np

from . import forecast, indices

DOCS = os.path.join(forecast.ROOT, "docs", "data")
VERIFICATION = os.path.join(DOCS, "verification.json")
SCENARIOS = os.path.join(DOCS, "scenarios.json")


def sigma() -> float:
    try:
        return float(json.load(open(VERIFICATION))["sigma_t_night"])
    except (OSError, KeyError, ValueError):
        return 1.5


def _flat(a, scale=1):
    return np.round(np.asarray(a) * scale).astype(int).ravel().tolist()


def payload(run: dict, mode: str, title: str) -> dict:
    f, st, local = run["fields"], run["static"], run["local"]
    nights, days = forecast.windows(local)
    lats, lons = st["wrf_lats"].astype(float), st["wrf_lons"].astype(float)
    reports = run["places"]
    return {
        "meta": {
            "mode": mode, "title": title,
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "source": "GFS (Open-Meteo) -> modelo de downscaling Iathoncitos (models/, el mismo de Kaggle)",
            "hours": [t.strftime("%Y-%m-%d %H:%M") for t in local],
            "rows": len(lats), "cols": len(lons),
            "lat": [float(lats.min()), float(lats.max())], "lon": [float(lons.min()), float(lons.max())],
            "frost_levels": list(indices.FROST_LEVELS), "frost_names": list(indices.FROST_NAMES),
            "frost_offset": indices.ALERT_OFFSET_T,
            "burn_levels": list(indices.BURN_ALERT_LEVELS), "burn_names": list(indices.BURN_NAMES),
            "sigma_t": sigma(), "rain": "rain24" in f,
        },
        "dem": _flat(st["dem"]),
        "hourly": {"t": [_flat(x, 10) for x in f["t"]], "rh": [_flat(x) for x in f["rh"]],
                   "wind": [_flat(x, 10) for x in f["wind"]], "ffwi": [_flat(x) for x in f["ffwi"]]},
        "nights": [{"date": d.isoformat(), "label": forecast.label(datetime.combine(d, datetime.min.time())),
                    "tmin": _flat(f["t"][idx].min(0), 10)} for d, idx in nights],
        "days": [{"date": d.isoformat(), "label": forecast.label(datetime.combine(d, datetime.min.time())),
                  "ffwi_max": _flat(f["ffwi"][idx].max(0))} for d, idx in days],
        "places": reports,
    }


def write(name: str, obj: dict) -> str:
    os.makedirs(DOCS, exist_ok=True)
    path = os.path.join(DOCS, f"{name}.json")
    json.dump(obj, open(path, "w"), ensure_ascii=False, separators=(",", ":"))
    return path


def register(sid: str, title: str, start: str, end: str) -> None:
    items = json.load(open(SCENARIOS)) if os.path.exists(SCENARIOS) else []
    items = [s for s in items if s["id"] != sid] + [{"id": sid, "title": title, "start": start, "end": end}]
    json.dump(sorted(items, key=lambda s: s["start"]), open(SCENARIOS, "w"), ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replay", nargs=4, metavar=("ID", "START", "END", "TITLE"),
                    help="past dates (YYYY-MM-DD) from the Open-Meteo GFS archive")
    a = ap.parse_args()
    if a.replay:
        sid, start, end, title = a.replay
        run = forecast.run(start_date=start, end_date=end, sigma=sigma())
        path = write(f"replay-{sid}", payload(run, "replay", title))
        register(sid, title, start, end)
    else:
        run = forecast.run(sigma=sigma())
        path = write("live", payload(run, "live", "Pronóstico en vivo"))
    print("written", path, f"({os.path.getsize(path) / 1e6:.1f} MB, {len(run['times'])} hours)")


if __name__ == "__main__":
    main()
