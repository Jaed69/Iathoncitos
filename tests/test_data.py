import numpy as np

from downscaling import data


def _times(start="2024-06-01 00", n=48, drop=()):
    import pandas as pd

    t = pd.date_range(start, periods=n, freq="h").strftime("%Y%m%d%H").to_numpy()
    return np.array([k for i, k in enumerate(t) if i not in drop])


def test_windows_stacks_past_and_future_frames():
    t = _times(n=6)
    X = np.arange(6, dtype=np.float32).reshape(6, 1, 1, 1)
    W = data.windows(X, t, lags=(1, 0, -1))
    assert W.shape == (6, 3, 1, 1, 1)
    assert W[2].ravel().tolist() == [1.0, 2.0, 3.0]


def test_windows_missing_hour_falls_back_to_nearest_frame_on_that_side():
    t = _times(n=6, drop=(1,))                      # hour 01 missing
    X = np.array([0, 2, 3, 4, 5], dtype=np.float32).reshape(5, 1, 1, 1)
    W = data.windows(X, t, lags=(2, 1, 0, -1, -2))
    # target 02: t-2 = 00 exists, t-1 = 01 missing -> falls back to t itself
    assert W[1].ravel().tolist() == [0.0, 2.0, 2.0, 3.0, 4.0]
    # first frame has no past, and its t+1 (hour 01) is missing: those fall back to t
    assert W[0].ravel().tolist() == [0.0, 0.0, 0.0, 0.0, 2.0]
    # last frame has no future
    assert W[4].ravel().tolist() == [3.0, 4.0, 5.0, 5.0, 5.0]


def test_climatology_scores_zero_and_perfect_prediction_scores_one():
    rng = np.random.default_rng(0)
    t = _times(n=72)
    Y = rng.normal(size=(72, 70, 35, 4)).astype(np.float32)
    clim = data.climatology(Y, t)
    s, num, den = data.score(clim[data.hour(t)], Y, t, clim)
    assert abs(s) < 1e-6 and np.allclose(num, den)
    assert data.score(Y, Y, t, clim)[0] == 1.0


def test_score_uses_only_scored_hours():
    t = _times(n=24)
    Y = np.zeros((24, 70, 35, 4), np.float32)
    clim = np.ones((24, 70, 35, 4), np.float32)
    pred = np.zeros_like(Y)
    pred[data.hour(t) % 3 != 0] = 100.0             # garbage only on unscored hours
    assert data.score(pred, Y, t, clim)[0] == 1.0
    assert data.score(pred, Y, t, clim, scored_only=False)[0] < 0


def test_folds_are_forward_chaining_and_disjoint():
    t = _times("2024-02-18 00", n=24 * 134)
    blocks = data.folds(t)
    assert [name for name, _, _ in blocks] == ["may", "jun1", "jun2"]
    for _, fit, val in blocks:
        assert not (fit & val).any()
        assert sorted(t[fit])[-1] < sorted(t[val])[0]
    vals = np.stack([v for _, _, v in blocks])
    assert vals.sum(0).max() == 1                    # validation blocks never overlap


def test_same_day_frame_points_to_00_utc():
    t = _times(n=30)
    idx = data.same_day_frame(t)
    assert idx[5] == 0 and idx[23] == 0 and idx[24] == 24 and idx[29] == 24


def test_interp_reproduces_a_linear_field_on_the_wrf_grid():
    st = data.load()["static"]
    lat, lon = np.meshgrid(st["gfs_lats"], st["gfs_lons"], indexing="ij")
    X = (2 * lat + 3 * lon)[None, ..., None].astype(np.float32)
    wlat, wlon = np.meshgrid(st["wrf_lats"], st["wrf_lons"], indexing="ij")
    out = data.interp(X, st)[0, ..., 0]
    assert np.abs(out - (2 * wlat + 3 * wlon)).max() < 1e-3


def test_recency_weights_decay_with_age_and_average_one():
    from downscaling import linear

    t = _times(n=24 * 40)
    w = linear.recency_weights(t, 20)
    assert abs(w.mean() - 1) < 1e-9 and w[-1] == w.max()
    assert abs(w[-1 - 24 * 20] / w[-1] - np.exp(-1)) < 1e-6      # 20 days older -> e^-1
    assert (linear.recency_weights(t, None) == 1).all()


def test_weighted_ridge_recovers_a_linear_map_and_ignores_zero_weight_outliers():
    from downscaling import linear

    rng = np.random.default_rng(0)
    t = _times(n=240)
    W = rng.normal(size=(240, 1, 17, 13, 4)).astype(np.float32)
    Y = np.repeat(W[:, 0, 8, 6, :][:, None, None, :], 70, 1).repeat(35, 2) * 2.0 + 1.0
    w = np.ones(240)
    bad = np.arange(240) < 24
    Yb = Y.copy()
    Yb[bad] += 50.0
    w[bad] = 1e-9
    model = linear.fit_ridge(W, Yb, t, lam=1e-3, weights=w)
    pred = linear.predict_ridge(model, W[~bad], t[~bad])
    assert np.abs(pred - Y[~bad]).max() < 0.05


def test_local_base_follows_a_level_shift_of_the_input():
    from downscaling import linear

    rng = np.random.default_rng(1)
    t = _times(n=24 * 10)
    Xi = rng.normal(size=(240, 70, 35, 4)).astype(np.float32)
    Y = 3.0 * Xi + 5.0
    model = linear.fit_local_base(Xi, Y, t)
    assert np.abs(linear.predict_local_base(model, Xi, t) - Y).max() < 1e-2
    shifted = linear.predict_local_base(model, Xi + 2.0, t)      # a colder/drier month: same shift, scaled
    assert np.abs(shifted - (Y + 6.0)).max() < 0.2
