import numpy as np
import pandas as pd

from downscaling import data, linear


def _toy(n_days=20, drift=0.5):
    t = pd.date_range("2024-03-01 00", periods=24 * n_days, freq="h").strftime("%Y%m%d%H").to_numpy()
    rng = np.random.default_rng(0)
    Xi = rng.normal(size=(len(t), 70, 35, 4)).astype(np.float32)
    day = np.arange(len(t))[:, None, None, None] / 24.0
    Y = (0.8 * Xi + drift * day + 0.1 * rng.normal(size=Xi.shape)).astype(np.float32)
    return Xi, Y, t


def test_default_path_unchanged():
    Xi, Y, t = _toy()
    h = data.hour(t)
    xclim, yclim = data.climatology(Xi, t), data.climatology(Y, t)
    ref = linear.fit_pixel_ols(Xi - xclim[h], Y - yclim[h])
    m = linear.fit_local_base(Xi, Y, t)
    np.testing.assert_array_equal(m["xclim"], xclim)
    np.testing.assert_array_equal(m["yclim"], yclim)
    np.testing.assert_array_equal(m["coef"], ref)
    np.testing.assert_array_equal(m["ols00"], linear.fit_pixel_ols(Xi[h == 0], Y[h == 0]))


def test_recency_weighted_base_follows_the_recent_level():
    Xi, Y, t = _toy()
    flat, rec = linear.fit_local_base(Xi, Y, t), linear.fit_local_base(Xi, Y, t, tau_days=3.0)
    w = linear.recency_weights(t, 3.0)
    h = data.hour(t)
    np.testing.assert_allclose(rec["yclim"][5], np.average(Y[h == 5], axis=0, weights=w[h == 5]), rtol=1e-4, atol=1e-4)
    assert (rec["yclim"] - flat["yclim"]).mean() > 1.0       # the drift makes the recent climatology higher
    np.testing.assert_array_equal(rec["ols00"], flat["ols00"])  # hour 00 stays unweighted


def test_last_days_climatology():
    Xi, Y, t = _toy()
    h = data.hour(t)
    m = linear.fit_local_base(Xi, Y, t, clim_days=5)
    last = t >= t[-1 - 24 * 5 + 1]
    np.testing.assert_allclose(m["yclim"], data.climatology(Y[last], t[last]), atol=1e-5)
    np.testing.assert_allclose(m["xclim"], data.climatology(Xi[last], t[last]), atol=1e-5)
