from datetime import datetime, timedelta

import numpy as np

from app import forecast, places
from downscaling import data


def test_windows_split_nights_across_midnight_and_days():
    t0 = datetime(2024, 7, 10, 0)
    local = [t0 + timedelta(hours=k) for k in range(48)]          # 10 Jul 00:00 .. 11 Jul 23:00
    nights, days = forecast.windows(local)
    assert [d.isoformat() for d, _ in nights] == ["2024-07-10"]   # 10 Jul 18:00 -> 11 Jul 09:00
    _, idx = nights[0]
    assert local[idx[0]].hour == 18 and local[idx[-1]] == datetime(2024, 7, 11, 9)
    assert [d.isoformat() for d, _ in days] == ["2024-07-10", "2024-07-11"]


def test_local_time_is_utc_minus_five():
    assert forecast.local_times(["2024071005"])[0] == datetime(2024, 7, 10, 0)


def test_every_place_falls_inside_the_grid_with_farm_bands_capped():
    st = {k: v for k, v in np.load(data.find("static.npz")).items()}
    located = places.locate(st)
    assert len(located) == len(places.PLACES)
    for p in located:
        assert p["dist_km"] < 3.0
        assert p["bands"]
        if p["kind"] == "pueblo":
            assert max(b["z0"] for b in p["bands"]) < places.FARM_TOP


def test_restart_hour_is_bridged_between_its_neighbours():
    """The reference restarts at 00 UTC and that hour jumps away from 23 and 01 UTC; the product keeps the series continuous."""
    times = np.array(["2026120822", "2026120823", "2026120900", "2026120901", "2026120902"])
    pred = np.zeros((5, 2, 2, 4), np.float32)
    pred[:, ..., 1] = np.array([10, 9, 3, 7, 6], np.float32)[:, None, None]
    out = forecast.bridge_restart_hour(pred, times)
    assert out[2, 0, 0, 1] == 8.0                       # mean of 23 and 01 UTC
    assert np.array_equal(out[[0, 1, 3, 4]], pred[[0, 1, 3, 4]])
    assert pred[2, 0, 0, 1] == 3.0                      # the input is not modified


def test_restart_hour_at_the_edge_or_after_a_gap_is_left_alone():
    times = np.array(["2026120900", "2026120901", "2026120923", "2026121100"])
    pred = np.arange(4 * 4, dtype=np.float32).reshape(4, 1, 1, 4)
    assert np.array_equal(forecast.bridge_restart_hour(pred, times), pred)
