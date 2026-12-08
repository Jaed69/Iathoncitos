import numpy as np
import pandas as pd
import pytest
import torch

from downscaling import data, pipeline


def _static():
    return {k: v for k, v in np.load(data.find("static.npz")).items() if k != "vars"}


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def _tiny_fit(**kw):
    n = 48 * 3
    t = pd.date_range("2024-03-01 00", periods=n, freq="h").strftime("%Y%m%d%H").to_numpy()
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 17, 13, 4)).astype(np.float32)
    Y = rng.normal(size=(n, 70, 35, 4)).astype(np.float32)
    cfg = pipeline.Config(epochs=1, wc=8, w=8, bs=48, amp=False)
    inp = pipeline.build_inputs(X, t, cfg)
    base = data.climatology(Y, t)[data.hour(t)]
    torch.manual_seed(0)
    return pipeline.fit_stage2(inp, Y, base, _static(), cfg, **kw)["state"], n


def _same(a, b):
    return all(torch.equal(a[k], b[k]) for k in a)


def test_default_path_is_unchanged_by_unit_sample_weights():
    (a, n), (b, _) = _tiny_fit(), _tiny_fit(sample_w=np.ones(_tiny_fit()[1]))
    assert _same(a, b)


def test_sample_weights_change_the_fit():
    (a, n) = _tiny_fit()
    w = np.ones(n)
    w[n // 2:] = 0.0
    assert not _same(a, _tiny_fit(sample_w=w)[0])
