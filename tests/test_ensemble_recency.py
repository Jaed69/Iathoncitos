import numpy as np
import pytest

from downscaling import data, ensemble, linear, pipeline


@pytest.fixture(scope="module")
def small():
    try:
        d = data.load()
    except FileNotFoundError:
        pytest.skip("competition data not available")
    sel = slice(len(d["ttr"]) - 24 * 12, None)              # last 12 days: fast, still several days old
    return d["Xtr"][sel], d["Ytr"][sel], d["ttr"][sel], d["static"]


def test_ridges_are_recency_weighted_by_default(small):
    X, Y, t, st = small
    art = ensemble.fit(X, Y, t, st, recipe=[], log=lambda m: None)
    w = linear.recency_weights(t, ensemble.RIDGE_TAU)
    h = data.hour(t)
    np.testing.assert_allclose(art["ridge"]["ridge"]["yclim"][7],
                               np.average(Y[h == 7], axis=0, weights=w[h == 7]), rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(art["ridge_uv"]["yclim"][7],
                               np.average(Y[h == 7][..., 2:], axis=0, weights=w[h == 7]), rtol=1e-4, atol=1e-3)


def test_ridge_tau_none_keeps_the_unweighted_fit(small):
    X, Y, t, st = small
    art = ensemble.fit(X, Y, t, st, recipe=[], log=lambda m: None, ridge_tau=None)
    cfg5 = pipeline.Config()
    inp5 = pipeline.build_inputs(X, t, cfg5)
    ref = linear.fit_linear_base(pipeline.window_of(inp5, cfg5), pipeline.xi_of(inp5, st), Y, t, cfg5.lam)
    np.testing.assert_allclose(art["ridge"]["ridge"]["yclim"], ref["ridge"]["yclim"], atol=1e-5)
    np.testing.assert_allclose(art["ridge_uv"]["yclim"], data.climatology(Y[..., 2:], t), rtol=1e-5, atol=1e-4)
