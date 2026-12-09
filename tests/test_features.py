import numpy as np
import pandas as pd

from downscaling import data, features


def _times(n=48, drop=()):
    t = pd.date_range("2024-06-01 00", periods=n, freq="h").strftime("%Y%m%d%H").to_numpy()
    return np.array([k for i, k in enumerate(t) if i not in drop])


def test_rolling_stats_uses_the_frames_within_the_window_and_survives_gaps():
    t = _times(n=40, drop=(5, 6))
    A = np.array([i for i in range(40) if i not in (5, 6)], dtype=np.float32)[:, None]
    mn, mx, me = features.rolling_stats(A, t, half=3)
    assert (mn[0, 0], mx[0, 0]) == (0.0, 3.0)                 # start of the sequence: only future frames
    assert (mn[4, 0], mx[4, 0]) == (1.0, 7.0) and np.isclose(me[4, 0], 3.4)  # hour 04: 01..04 and 07
    assert (mn[-1, 0], mx[-1, 0]) == (36.0, 39.0)


def test_wind_channels_keeps_the_gfs_variables_and_adds_the_documented_terms():
    t = _times(n=30)
    X = np.zeros((30, 2, 2, 4), np.float32)
    X[..., 1] = (features.T_REF + np.arange(30))[:, None, None]   # T rises 1 K per hour
    X[..., 2], X[..., 3] = 3.0, 4.0                               # speed 5 m/s everywhere
    out = features.wind_channels(X, t)
    assert out.shape == (30, 2, 2, 4 + features.N_WIND) and out.dtype == np.float32
    assert np.array_equal(out[..., :4], X)
    s, su, sv, tu, tv, dtr, du, dv, calm = out[15, 0, 0, 4:]
    assert (s, su, sv) == (5.0, 15.0, 20.0)
    assert (tu, tv) == (45.0, 60.0)                               # (T - T_REF) = 15 K at hour 15
    assert (dtr, du, dv) == (24.0, 72.0, 96.0)                    # +-12 h window spans 24 K
    assert np.isclose(calm, np.exp(-5.0 / features.CALM_SPEED))


def test_day_context_returns_min_max_mean_frames():
    t = _times(n=30)
    X = np.arange(30, dtype=np.float32).reshape(30, 1, 1, 1) * np.ones((1, 2, 2, 4), np.float32)
    ctx = features.day_context(X, t)
    assert ctx.shape == (30, 3, 2, 2, 4)
    assert ctx[15, :, 0, 0, 0].tolist() == [3.0, 27.0, 15.0]


def test_paired_bootstrap_is_zero_for_equal_models_and_positive_for_a_better_one():
    rng = np.random.default_rng(0)
    t = _times(n=24 * 6)
    Y = rng.normal(size=(len(t), 70, 35, 4)).astype(np.float32)
    clim = data.climatology(Y, t)
    noisy = Y + rng.normal(size=Y.shape).astype(np.float32)
    same = data.paired_bootstrap(noisy, noisy, Y, t, clim, n=200)
    assert same["delta"] == 0.0 and same["lo"] == 0.0 and same["hi"] == 0.0
    better = data.paired_bootstrap(Y + 0.5 * (noisy - Y), noisy, Y, t, clim, n=200)
    assert better["delta"] > 0 and better["lo"] > 0 and better["p_better"] == 1.0
