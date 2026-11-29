import numpy as np
import pytest

from app import indices


def test_dew_point_matches_magnus_reference():
    assert indices.dew_point(20.0, 50.0) == pytest.approx(9.26, abs=0.05)
    assert indices.dew_point(5.0, 100.0) == pytest.approx(5.0, abs=1e-6)


def test_wind_speed_from_components():
    assert indices.wind_speed(3.0, -4.0) == pytest.approx(5.0)


def test_wind_chill_environment_canada_and_validity_range():
    # Environment Canada table: -10 °C with 20 km/h wind feels like about -18
    assert indices.wind_chill(-10.0, 20 / 3.6) == pytest.approx(-17.9, abs=0.1)
    # outside the validity range the air temperature is returned unchanged
    assert indices.wind_chill(15.0, 10.0) == pytest.approx(15.0)
    assert indices.wind_chill(-5.0, 0.5) == pytest.approx(-5.0)


def test_fosberg_index_reference_values_and_monotonicity():
    # 20 °C (68 °F), RH 30 %, calm -> 2.18; with 10 mph wind -> 21.9
    assert indices.fosberg(20.0, 30.0, 0.0) == pytest.approx(2.18, abs=0.02)
    assert indices.fosberg(20.0, 30.0, 10 / 2.23694) == pytest.approx(21.9, abs=0.1)
    drier = indices.fosberg(20.0, np.array([80.0, 50.0, 20.0, 5.0]), 5.0)
    assert np.all(np.diff(drier) > 0)
    windier = indices.fosberg(20.0, 30.0, np.array([0.0, 3.0, 6.0, 12.0]))
    assert np.all(np.diff(windier) > 0)
    assert 0 <= indices.fosberg(35.0, 1.0, 40.0) <= 100


def test_hot_dry_windy_is_vpd_times_wind():
    # es(20 °C) = 23.37 hPa, VPD at 50 % = 11.69 hPa, wind 5 m/s
    assert indices.hot_dry_windy(20.0, 50.0, 5.0) == pytest.approx(58.4, abs=0.3)
    assert indices.hot_dry_windy(10.0, 100.0, 8.0) == pytest.approx(0.0, abs=1e-6)


def test_frost_tiers_follow_thresholds():
    t = np.array([5.0, 2.0, 0.5, 0.0, -1.0, -2.0, -4.9, -5.0, -9.0])
    assert indices.frost_tier(t).tolist() == [0, 1, 1, 2, 2, 3, 3, 4, 4]


def test_burn_danger_classes_follow_ffwi_thresholds():
    f = np.array([0.0, 14.9, 15.0, 29.9, 30.0, 49.9, 50.0, 90.0])
    assert indices.burn_danger(f).tolist() == [0, 0, 1, 1, 2, 2, 3, 3]


def test_probability_below_threshold_uses_validation_error():
    assert indices.prob_below(0.0, 0.0, 1.5) == pytest.approx(0.5)
    assert indices.prob_below(-3.0, 0.0, 1.5) == pytest.approx(0.977, abs=0.001)
    assert indices.prob_below(3.0, 0.0, 1.5) == pytest.approx(0.023, abs=0.001)


def test_alert_rules_shift_frost_levels_and_scale_burn_levels():
    assert indices.frost_tier(0.4, offset=0.5) == 2 and indices.frost_tier(0.4) == 1
    assert indices.BURN_ALERT_LEVELS == (13.5, 27.0, 45.0)
    assert indices.burn_danger(28.0, indices.BURN_ALERT_LEVELS) == 2 and indices.burn_danger(28.0) == 1
