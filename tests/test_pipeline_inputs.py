import numpy as np
import pandas as pd

from downscaling import features, linear, pipeline


def _times(n=30):
    return pd.date_range("2024-06-01 00", periods=n, freq="h").strftime("%Y%m%d%H").to_numpy()


def test_build_inputs_default_is_the_plain_gfs_window():
    X = np.random.default_rng(0).normal(size=(30, 17, 13, 4)).astype(np.float32)
    inp = pipeline.build_inputs(X, _times(), pipeline.Config())
    assert inp["W"].shape == (30, 5, 17, 13, 4)
    assert np.array_equal(inp["W"][:, inp["i0"]], X)


def test_wind_and_day_inputs_extend_the_net_input_but_not_the_linear_one():
    X = np.random.default_rng(0).normal(size=(30, 17, 13, 4)).astype(np.float32)
    cfg = pipeline.Config(wind_feats=True, day_ctx=True)
    inp = pipeline.build_inputs(X, _times(), cfg)
    assert inp["W"].shape == (30, 5 + 3, 17, 13, 4 + features.N_WIND)
    assert pipeline.n_extra(cfg) == 3
    plain = pipeline.build_inputs(X, _times(), pipeline.Config())
    assert np.array_equal(pipeline.window_of(inp, cfg), pipeline.window_of(plain, pipeline.Config()))


def test_ridge_accepts_extra_channels_and_a_subset_of_output_variables():
    rng = np.random.default_rng(0)
    t = _times(48)
    W = rng.normal(size=(48, 2, 17, 13, 6)).astype(np.float32)
    Y = rng.normal(size=(48, 70, 35, 2)).astype(np.float32)
    model = linear.fit_ridge(W, Y, t, lam=1e-6)
    pred = linear.predict_ridge(model, W, t)
    assert pred.shape == Y.shape
    assert np.abs(pred - Y).max() < 1e-2                 # more features than samples: it interpolates
