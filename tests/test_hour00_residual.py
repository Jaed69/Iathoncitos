import numpy as np
import pandas as pd
import pytest

from downscaling import data, ensemble, linear


def _toy(n_days=40):
    t = pd.date_range("2024-03-01 00", periods=24 * n_days, freq="h").strftime("%Y%m%d%H").to_numpy()
    rng = np.random.default_rng(0)
    W = (rng.normal(size=(len(t), 5, 1, 1, 4)) + 0.1 * rng.normal(size=(len(t), 5, 17, 13, 4))).astype(np.float32)  # smooth fields
    Xi = rng.normal(size=(len(t), 70, 35, 4)).astype(np.float32)
    far = W[:, 2, ..., 1].mean((1, 2))[:, None, None, None]         # field mean of the centre frame: no pixel OLS sees it
    Y = (0.5 * Xi + 2.0 * far + 0.05 * rng.normal(size=Xi.shape)).astype(np.float32)
    return W, Xi, Y, t


def test_default_keeps_the_plain_hour00_ols():
    W, Xi, Y, t = _toy(8)
    m = linear.fit_linear_base(W, Xi, Y, t, 1e4)
    assert m.get("res00") is None
    h = data.hour(t)
    np.testing.assert_array_equal(linear.predict_linear_base(m, W, Xi, t)[h == 0],
                                  linear.predict_pixel_ols(m["ols00"], Xi[h == 0]))


def test_residual_model_recovers_what_the_pixel_ols_cannot_see_and_only_touches_hour00():
    W, Xi, Y, t = _toy()
    h = data.hour(t)
    fit, val = np.arange(len(t)) < 24 * 30, np.arange(len(t)) >= 24 * 30
    plain = linear.fit_linear_base(W[fit], Xi[fit], Y[fit], t[fit], 1e4)
    res = linear.fit_linear_base(W[fit], Xi[fit], Y[fit], t[fit], 1e4, res00_lam=1.0)
    p0, p1 = (linear.predict_linear_base(m, W[val], Xi[val], t[val]) for m in (plain, res))
    v0 = h[val] == 0
    rmse = lambda p: float(np.sqrt(((p[v0] - Y[val][v0]) ** 2).mean()))
    assert rmse(p1) < 0.8 * rmse(p0)
    np.testing.assert_array_equal(p0[~v0], p1[~v0])


def test_residual_model_survives_save_and_load(tmp_path):
    try:
        d = data.load()
    except FileNotFoundError:
        pytest.skip("competition data not available")
    sel = slice(len(d["ttr"]) - 24 * 12, None)
    X, Y, t, st = d["Xtr"][sel], d["Ytr"][sel], d["ttr"][sel], d["static"]
    art = ensemble.fit(X, Y, t, st, recipe=[], log=lambda m: None)
    assert art["ridge"]["res00"] is not None                        # on in the recipe
    ensemble.save(art, str(tmp_path), rank=50)
    back = ensemble.load(str(tmp_path))
    h = data.hour(t)
    a, b = (ensemble.predict(m, X, t)[h == 0] for m in (art, back))
    np.testing.assert_allclose(a, b, atol=2e-3)
    art["ridge"]["res00"] = None
    assert float(np.abs(ensemble.predict(art, X, t)[h == 0] - a).max()) > 1e-3     # the residual model does act
