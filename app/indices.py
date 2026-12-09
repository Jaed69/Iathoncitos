"""Decision indices computed only from the model outputs: 2-m temperature, relative humidity and wind.

All functions are vectorised (numpy arrays or scalars). Temperatures in °C, RH in %, wind in m/s.

References
- Dew point: Magnus formula with Sonntag (1990) constants a = 17.62, b = 243.12 °C.
- Wind chill: Environment Canada / NWS 2001 index, valid for T <= 10 °C and wind > 4.8 km/h.
- Fosberg Fire Weather Index (FFWI): Fosberg (1978), equilibrium moisture content of Simard (1968);
  0-100 scale, NOAA SPC treats >= 50 as significant fire weather. Uses no precipitation.
- Hot-Dry-Windy index (HDW): Srock et al. (2018), vapour pressure deficit (hPa) x wind (m/s);
  computed here at the surface, not over the lowest 500 m as in the original.
- Frost tiers: FAO meteorological frost (air <= 0 °C); common potato damage below about -2 °C;
  2 °C is a watch level because plant surfaces cool 1-3 °C below 2-m air on clear nights.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

FROST_LEVELS = (2.0, 0.0, -2.0, -5.0)          # tier 1..4 when T <= level
FROST_NAMES = ("sin helada", "vigilancia", "helada", "helada fuerte", "helada severa")
BURN_LEVELS = (15.0, 30.0, 50.0)               # FFWI thresholds for classes 1..3 (design choice)
RAIN_DRY, RAIN_SOAKED = 0.5, 5.0               # mm in 24 h: no effect below, no burn danger above
BURN_NAMES = ("bajo", "moderado", "alto", "muy alto")
# Warning rules calibrated on the validation fold (16-30 Jun 2024, `python -m app.verify`): the model
# smooths extremes (+1.06 °C bias on frost hours), so a forecast <= 0.5 °C already warns of frost
# (best CSI 0.39 vs 0.29 at 0 °C) and the FFWI levels are scaled by 0.9 (high from 27, best CSI 0.44).
ALERT_OFFSET_T = 0.5
BURN_ALERT_LEVELS = tuple(round(0.9 * x, 1) for x in BURN_LEVELS)


def kelvin_to_celsius(t):
    return np.asarray(t) - 273.15


def wind_speed(u, v):
    return np.hypot(u, v)


def saturation_vapour_pressure(t):
    """hPa over water (Bolton 1980)."""
    t = np.asarray(t, float)
    return 6.112 * np.exp(17.67 * t / (t + 243.5))


def dew_point(t, rh):
    t = np.asarray(t, float)
    rh = np.clip(np.asarray(rh, float), 0.1, 100.0)
    a, b = 17.62, 243.12
    g = np.log(rh / 100.0) + a * t / (b + t)
    return b * g / (a - g)


def wind_chill(t, wind):
    """Feels-like temperature (°C). Outside the validity range returns the air temperature."""
    t = np.asarray(t, float)
    v = np.asarray(wind, float) * 3.6                 # km/h
    vp = np.power(np.maximum(v, 1e-6), 0.16)
    wc = 13.12 + 0.6215 * t - 11.37 * vp + 0.3965 * t * vp
    return np.where((t <= 10.0) & (v > 4.8), wc, t)


def fosberg(t, rh, wind):
    """Fosberg Fire Weather Index, 0-100."""
    tf = np.asarray(t, float) * 9 / 5 + 32
    h = np.clip(np.asarray(rh, float), 0.0, 100.0)
    u = np.asarray(wind, float) * 2.23694             # mph
    m = np.where(h < 10, 0.03229 + 0.281073 * h - 0.000578 * h * tf,
                 np.where(h <= 50, 2.22749 + 0.160107 * h - 0.01478 * tf,
                          21.0606 + 0.005565 * h ** 2 - 0.00035 * h * tf - 0.483199 * h))
    x = np.clip(m / 30.0, 0.0, 1.0)
    eta = 1 - 2 * x + 1.5 * x ** 2 - 0.5 * x ** 3
    return np.clip(eta * np.sqrt(1 + u ** 2) / 0.3002, 0.0, 100.0)


def rain_damping(rain24):
    """Factor 0-1 for the Fosberg index from the rain (mm) of the previous 24 hours.

    Fosberg has no rain term. Up to RAIN_DRY mm the grass counts as dry (factor 1); from RAIN_SOAKED
    mm it counts as soaked (factor 0); linear in between. The limits are a design choice, not a fit."""
    r = np.asarray(rain24, float)
    return np.clip(1.0 - (r - RAIN_DRY) / (RAIN_SOAKED - RAIN_DRY), 0.0, 1.0)


def hot_dry_windy(t, rh, wind):
    es = saturation_vapour_pressure(t)
    vpd = es * (1 - np.clip(np.asarray(rh, float), 0.0, 100.0) / 100.0)
    return vpd * np.asarray(wind, float)


def frost_tier(t, offset: float = 0.0):
    """0 = none, 1 = watch (<= 2 °C), 2 = frost (<= 0), 3 = strong (<= -2), 4 = severe (<= -5).

    `offset` shifts every level up (ALERT_OFFSET_T for forecasts, 0 for observed values)."""
    t = np.asarray(t, float)
    return sum((t <= level + offset).astype(int) for level in FROST_LEVELS)


def burn_danger(ffwi, levels=BURN_LEVELS):
    """0 = low, 1 = moderate, 2 = high, 3 = very high (BURN_ALERT_LEVELS for forecasts)."""
    f = np.asarray(ffwi, float)
    return sum((f >= level).astype(int) for level in levels)


def prob_below(pred, threshold, sigma):
    """P(true <= threshold) assuming a Gaussian error with the validation RMSE `sigma`."""
    return norm.cdf((threshold - np.asarray(pred, float)) / sigma)
