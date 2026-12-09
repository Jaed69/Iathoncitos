from datetime import datetime, timedelta

import numpy as np

from app import alerts, forecast, indices, rain

DAY = [datetime(2026, 12, 8, 6) + timedelta(hours=k) for k in range(13)]
DRY = dict(temp=np.full(13, 22.0), rh=np.full(13, 15.0), wind=np.full(13, 9.0))


def test_rain_damping_keeps_dry_ground_and_cancels_soaked_ground():
    d = indices.rain_damping(np.array([0.0, 0.5, 2.75, 5.0, 30.0]))
    assert d[0] == 1.0 and d[1] == 1.0
    assert 0.0 < d[2] < 1.0
    assert d[3] == 0.0 and d[4] == 0.0


def test_burn_summary_without_rain_is_unchanged():
    base = alerts.burn_summary(DAY, **DRY)
    assert base["level"] >= 2
    assert "rain_mm" not in base and "rain_lowered" not in base
    dry = alerts.burn_summary(DAY, **DRY, rain24=np.zeros(13))
    assert dry["level"] == base["level"] and dry["hourly_level"] == base["hourly_level"]
    assert dry["rain_mm"] == 0.0 and dry["rain_lowered"] is False


def test_burn_summary_lowers_the_danger_after_rain():
    wet = alerts.burn_summary(DAY, **DRY, rain24=np.full(13, 12.0))
    assert wet["level"] == 0 and wet["ffwi_max"] == 0
    assert wet["rain_mm"] == 12.0 and wet["rain_lowered"] is True
    assert len(wet["low_hours"]) == 13


def test_burn_message_says_why_the_danger_dropped():
    wet = alerts.burn_summary(DAY, **DRY, rain24=np.full(13, 12.0))
    msg = alerts.burn_message("Recuay", "martes 8 de diciembre", wet)
    assert "12 mm de lluvia" in msg
    dry = alerts.burn_summary(DAY, **DRY, rain24=np.zeros(13))
    assert "lluvia" not in alerts.burn_message("Recuay", "martes 8 de diciembre", dry)
    assert "lluvia" not in alerts.burn_message("Recuay", "martes 8 de diciembre", alerts.burn_summary(DAY, **DRY))


def test_accumulate_sums_the_24_hours_that_end_at_each_forecast_hour():
    t0 = datetime(2026, 12, 7, 0)
    rtimes = [(t0 + timedelta(hours=k)).strftime("%Y%m%d%H") for k in range(48)]
    hourly = np.zeros((48, 2, 2))
    hourly[10] = 3.0                       # 3 mm fell in the hour ending 7 Dec 10 UTC
    acc = rain.accumulate(hourly, rtimes, [rtimes[9], rtimes[10], rtimes[33], rtimes[34]])
    assert acc.shape == (4, 2, 2)
    assert acc[:, 0, 0].tolist() == [0.0, 3.0, 3.0, 0.0]


def test_to_grid_interpolates_the_coarse_grid_onto_the_model_pixels():
    static = {"gfs_lats": np.array([-8.0, -9.0, -10.0]), "gfs_lons": np.array([-78.0, -77.0]),
              "wrf_lats": np.array([-9.5, -8.5, -8.0]), "wrf_lons": np.array([-78.0, -77.5, -77.0])}
    coarse = np.zeros((1, 3, 2))
    coarse[0, :, 1] = [0.0, 10.0, 20.0]    # east column grows southwards
    fine = rain.to_grid(coarse, static)
    assert fine.shape == (1, 3, 3)
    assert np.allclose(fine[0, :, 2], [15.0, 5.0, 0.0])
    assert np.allclose(fine[0, 0], [0.0, 7.5, 15.0])


def test_fields_lower_the_fire_index_only_where_it_rained():
    pred = np.zeros((2, 3, 3, 4))
    pred[..., 0], pred[..., 1], pred[..., 2] = 15.0, 295.15, 9.0
    dry = forecast.fields(pred)
    r24 = np.zeros((2, 3, 3))
    r24[:, 0, 0] = 20.0
    wet = forecast.fields(pred, r24)
    assert wet["ffwi"][0, 0, 0] == 0.0
    assert np.allclose(wet["ffwi"][:, 1:, 1:], dry["ffwi"][:, 1:, 1:])
    assert np.allclose(wet["t"], dry["t"])


def test_rain_request_retries_after_a_network_timeout(monkeypatch):
    calls = []

    class Ok:
        status_code = 200

        def json(self):
            return {"hourly": {"time": [], "precipitation": []}}

    def fake_get(url, params=None, timeout=None):
        calls.append(url)
        if len(calls) == 1:
            raise rain.requests.exceptions.ReadTimeout("slow")
        return Ok()

    monkeypatch.setattr(rain.requests, "get", fake_get)
    monkeypatch.setattr(rain.time, "sleep", lambda s: None)
    assert rain._get("https://example.invalid", {}) == [{"hourly": {"time": [], "precipitation": []}}]
    assert len(calls) == 2
