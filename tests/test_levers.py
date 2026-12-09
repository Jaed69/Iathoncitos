import numpy as np
import pandas as pd
import pytest
import torch

from downscaling import data, pipeline
from train.experiments import e15_levers


def _static():
    return {k: v for k, v in np.load(data.find("static.npz")).items() if k != "vars"}


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)    # deterministic and off the shared GPU


def _tiny_fit(**over):
    n = 48 * 3                                              # six days of hourly samples keep it fast
    t = pd.date_range("2024-03-01 00", periods=n, freq="h").strftime("%Y%m%d%H").to_numpy()
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 17, 13, 4)).astype(np.float32)
    Y = rng.normal(size=(n, 70, 35, 4)).astype(np.float32)
    cfg = pipeline.Config(epochs=1, wc=8, w=8, bs=48, amp=False, **over)
    inp = pipeline.build_inputs(X, t, cfg)
    base = data.climatology(Y, t)[data.hour(t)]
    torch.manual_seed(0)
    return pipeline.fit_stage2(inp, Y, base, _static(), cfg)["state"]


def _same(a, b):
    return all(torch.equal(a[k], b[k]) for k in a)


def test_default_path_ignores_the_fine_tune_fields():
    assert pipeline.Config().ft_epochs == 0
    assert _same(_tiny_fit(), _tiny_fit(ft_lr=1e-2, ft_weeks=1.0, ft_ema=0.5))   # inert while ft_epochs = 0


def test_fine_tune_changes_the_weights_and_uses_only_the_newest_samples():
    base = _tiny_fit()
    tuned = _tiny_fit(ft_epochs=1, ft_weeks=1.0 / 7, ft_lr=1e-3)
    assert not _same(base, tuned)
    again = _tiny_fit(ft_epochs=1, ft_weeks=1.0 / 7, ft_lr=1e-3)
    assert _same(tuned, again)                              # deterministic


def test_smooth_never_crosses_00_utc_and_keeps_the_hour_00_frame():
    t = pd.date_range("2024-06-01 00", periods=48, freq="h").strftime("%Y%m%d%H").to_numpy()
    p = np.zeros((48, 1, 1, 1), np.float32)
    p[0], p[24], p[23] = 100.0, 100.0, 8.0                   # a 00 UTC spike, and the last hour of day 1
    out = e15_levers.smooth(p, t, [0.25, 0.5, 0.25])
    assert out[0, 0, 0, 0] == 100.0 and out[24, 0, 0, 0] == 100.0   # hour 00 unchanged
    assert out[1, 0, 0, 0] == 0.0                            # the 00 spike does not leak into hour 01
    assert out[23, 0, 0, 0] == pytest.approx(8.0 * 2 / 3)    # renormalised kernel at the day edge


def test_pixel_ols_weights_default_to_plain_least_squares_and_follow_recent_samples():
    from downscaling import linear
    rng = np.random.default_rng(0)
    n = 40
    Xi = rng.normal(size=(n, 3, 2, 4)).astype(np.float32)
    slope = np.where(np.arange(n) < n // 2, 1.0, 3.0).astype(np.float32)      # the relation drifts
    Y = (Xi * slope[:, None, None, None]).astype(np.float32)
    plain = linear.fit_pixel_ols(Xi, Y)
    assert np.allclose(plain, linear.fit_pixel_ols(Xi, Y, np.ones(n)), atol=1e-6)
    recent = linear.fit_pixel_ols(Xi, Y, np.where(slope == 3.0, 1.0, 1e-3))
    assert abs(recent[0, 0, 0, 0] - 3.0) < abs(plain[0, 0, 0, 0] - 3.0)
