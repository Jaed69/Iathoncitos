from datetime import datetime, timedelta

import numpy as np
import pytest

from app import alerts


def hours(start, n):
    t0 = datetime.fromisoformat(start)
    return [t0 + timedelta(hours=k) for k in range(n)]


def test_frost_summary_reports_minimum_start_and_duration():
    t_local = hours("2024-07-10T18:00", 16)                    # 18:00 .. 09:00
    temp = np.array([6, 4, 3, 2, 1, 0.8, -0.5, -1, -2.5, -3, -2, -1, 0.8, 2, 4, 7], float)
    s = alerts.frost_summary(t_local, temp, sigma=1.0, offset=0.0)
    assert s["tmin"] == pytest.approx(-3.0)
    assert s["tmin_time"] == "03:00"
    assert s["first_below0"] == "00:00"
    assert s["hours_below0"] == 6
    assert s["tier"] == 3
    assert s["p_below0"] > 0.99


def test_frost_summary_applies_calibrated_warning_offset():
    t_local = hours("2024-07-10T18:00", 16)
    temp = np.array([6, 4, 3, 2, 1.5, 1, 0.4, 0.2, 0.3, 0.6, 1, 2, 3, 4, 5, 6], float)
    s = alerts.frost_summary(t_local, temp, sigma=1.0, offset=0.5)
    assert s["tier"] == 2 and s["hours_below0"] == 3 and s["first_below0"] == "00:00"
    assert alerts.frost_summary(t_local, temp, sigma=1.0, offset=0.0)["tier"] == 1


def test_frost_summary_without_frost():
    t_local = hours("2024-07-10T18:00", 16)
    s = alerts.frost_summary(t_local, np.full(16, 8.0), sigma=1.0)
    assert s["tier"] == 0 and s["hours_below0"] == 0 and s["first_below0"] is None


def test_burn_summary_finds_peak_and_low_danger_hours():
    t_local = hours("2024-08-05T06:00", 13)                    # 06:00 .. 18:00
    temp = np.array([5, 8, 12, 16, 19, 21, 22, 22, 21, 19, 16, 12, 9], float)
    rh = np.array([90, 80, 60, 40, 25, 15, 12, 12, 15, 25, 40, 60, 80], float)
    wind = np.array([1, 1, 2, 3, 5, 7, 10, 10, 7, 5, 3, 2, 1], float)
    s = alerts.burn_summary(t_local, temp, rh, wind)
    assert s["level"] == 3
    assert s["peak_time"] == "12:00"
    assert s["rh_min"] == pytest.approx(12)
    assert s["wind_max_kmh"] == pytest.approx(36.0)
    assert "06:00" in s["low_hours"] and "12:00" not in s["low_hours"]


def test_confidence_words():
    assert alerts.confidence(0.9) == "alta"
    assert alerts.confidence(0.6) == "media"
    assert alerts.confidence(0.3) == "baja"


def test_frost_message_has_action_and_source():
    s = {"tmin": -3.0, "tmin_time": "05:00", "first_below0": "00:00", "hours_below0": 6,
         "tier": 3, "p_below0": 0.95}
    msg = alerts.frost_message("Recuay", "jueves 10", s, band="3500-4000 m")
    assert "Recuay" in msg and "-3" in msg and "Helada desde las 00:00" in msg and "6 horas" in msg
    assert "Qué hacer" in msg and "SENAMHI" in msg and "alta" in msg


def test_burn_message_discourages_burning_when_high():
    s = {"level": 3, "ffwi_max": 62, "peak_time": "13:00", "rh_min": 12, "wind_max_kmh": 29,
         "low_hours": ["06:00", "07:00"]}
    msg = alerts.burn_message("Huaraz", "viernes 11", s)
    assert "MUY ALTO" in msg and "No queme" in msg and "06:00" in msg


def test_share_link_is_url_encoded_whatsapp_link():
    link = alerts.share_link("Helada -3 °C a las 05:00")
    assert link.startswith("https://wa.me/?text=")
    assert " " not in link
