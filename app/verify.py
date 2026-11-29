"""Public verification of the product: how well the model detects frost and burn danger.

Trains the final ensemble recipe on the data before 16 Jun 2024 and compares it with the WRF
reference for 16-30 Jun 2024 (official training data, never seen by that fit), against two
simple baselines: the raw GFS interpolated to 3 km and the GFS corrected by altitude
(-6.5 K/km). Writes docs/data/verification.json, used by the web panel and by the alert
confidence (night-time temperature error by local hour).

    python -m app.verify            # ~8 min on a GPU, the predictions are cached
"""
from __future__ import annotations

import json
import os

import numpy as np
from scipy.ndimage import uniform_filter

from downscaling import data, ensemble, features

from . import indices

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CACHE = os.path.join(ROOT, "cache", "preds", "ensemble_jun2.npy")
OUT = os.path.join(ROOT, "docs", "data", "verification.json")
LAPSE = 6.5e-3


def night_mask(times) -> np.ndarray:
    local = (data.hour(times) - 5) % 24
    return (local >= 18) | (local <= 9)


def day_mask(times) -> np.ndarray:
    local = (data.hour(times) - 5) % 24
    return (local >= 9) & (local <= 17)


def contingency(pred_event: np.ndarray, true_event: np.ndarray) -> dict:
    hits = int((pred_event & true_event).sum())
    misses = int((~pred_event & true_event).sum())
    false = int((pred_event & ~true_event).sum())
    return {"events": hits + misses, "hits": hits, "misses": misses, "false_alarms": false,
            "pod": round(hits / max(hits + misses, 1), 3),
            "far": round(false / max(hits + false, 1), 3),
            "csi": round(hits / max(hits + misses + false, 1), 3)}


def predictions():
    d = data.load()
    _, fit, val = data.folds(d["ttr"])[-1]
    if os.path.exists(CACHE):
        pred = np.load(CACHE)
    else:
        art = ensemble.fit(d["Xtr"][fit], d["Ytr"][fit], d["ttr"][fit], d["static"])
        pred = ensemble.predict(art, d["Xtr"][val], d["ttr"][val], d["static"])
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        np.save(CACHE, pred.astype(np.float32))
    return d, val, pred


def main():
    d, val, pred = predictions()
    st, times, true = d["static"], d["ttr"][val], d["Ytr"][val]
    gfs = data.interp(d["Xtr"][val], st)
    dz = st["dem"] - uniform_filter(st["dem"], 2 * features.GFS_PIXELS + 1, mode="nearest")
    gfs_lapse = gfs.copy()
    gfs_lapse[..., 1] -= LAPSE * dz
    models = {"modelo 3 km": pred, "GFS interpolado": gfs, "GFS + corrección por altura": gfs_lapse}

    night, day = night_mask(times), day_mask(times)
    farm = st["dem"] < 4500
    t_true = indices.kelvin_to_celsius(true[..., 1])
    report = {"period": "16-30 jun 2024 (validación: el modelo no vio estos días)",
              "reference": "WRF 3 km (data oficial de la competencia)", "frost": {}, "burn": {},
              "rmse_t_night": {}}
    for name, p in models.items():
        t = indices.kelvin_to_celsius(p[..., 1])
        sel = night[:, None, None] & farm[None]
        report["frost"][name] = contingency((t <= 0)[sel], (t_true <= 0)[sel])
        report["rmse_t_night"][name] = round(float(np.sqrt(((t - t_true)[sel] ** 2).mean())), 2)
        f_pred = indices.fosberg(t, np.clip(p[..., 0], 0, 100), indices.wind_speed(p[..., 2], p[..., 3]))
        f_true = indices.fosberg(t_true, true[..., 0], indices.wind_speed(true[..., 2], true[..., 3]))
        c_pred, c_true = indices.burn_danger(f_pred)[day], indices.burn_danger(f_true)[day]
        report["burn"][name] = {"exact_class": round(float((c_pred == c_true).mean()), 3),
                                "within_one_class": round(float((abs(c_pred - c_true) <= 1).mean()), 3),
                                **contingency(c_pred >= 2, c_true >= 2)}
        if name == "modelo 3 km":                       # the warning rules the product uses
            rule = "modelo 3 km · regla de aviso del producto"
            report["frost"][rule] = contingency((t <= indices.ALERT_OFFSET_T)[sel], (t_true <= 0)[sel])
            report["rmse_t_night"][rule] = report["rmse_t_night"][name]
            c_rule = indices.burn_danger(f_pred, indices.BURN_ALERT_LEVELS)[day]
            report["burn"][rule] = {"exact_class": round(float((c_rule == c_true).mean()), 3),
                                    "within_one_class": round(float((abs(c_rule - c_true) <= 1).mean()), 3),
                                    **contingency(c_rule >= 2, c_true >= 2)}
    t = indices.kelvin_to_celsius(pred[..., 1])
    err = (t - t_true)[:, farm]
    local = (data.hour(times) - 5) % 24
    report["sigma_t_by_local_hour"] = {int(h): round(float(np.sqrt((err[local == h] ** 2).mean())), 2)
                                       for h in range(24) if (local == h).any()}
    report["sigma_t_night"] = report["rmse_t_night"]["modelo 3 km"]
    report["frost_bias_on_frost_hours"] = round(float((t - t_true)[night[:, None, None] & farm[None] & (t_true <= 0)].mean()), 2)
    report["alert_rules"] = {"frost_offset_c": indices.ALERT_OFFSET_T, "burn_levels": list(indices.BURN_ALERT_LEVELS)}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(report, open(OUT, "w"), ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
