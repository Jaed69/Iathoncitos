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
