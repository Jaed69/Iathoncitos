import numpy as np
import torch

from downscaling import senet


def _static():
    return {"dem": np.random.default_rng(0).random((70, 35)), "wrf_lats": np.linspace(0, 1, 70),
            "wrf_lons": np.linspace(0, 1, 35), "gfs_lats": np.linspace(1, 0, 17), "gfs_lons": np.linspace(0, 1, 13)}


def test_inputs_follow_the_lags_and_the_net_maps_them_to_a_zero_residual_per_variable():
    t = np.array([f"202406{d:02d}{h:02d}" for d in (1, 2) for h in range(24)])
    X = np.arange(len(t), dtype=np.float32)[:, None, None, None] * np.ones((1, 17, 13, 4), np.float32)
    past = senet.inputs(X, t, _static(), (6, 3, 2, 1, 0))
    assert past.shape == (48, 20, 70, 35)
    assert np.allclose(past[30, :4], 24 + 6 - 6)                   # 6 hours back from 06 UTC of day 2 = 00 UTC
    assert np.allclose(past[30, -4:], 30) and np.allclose(past[30, 4:8], 27)
    cfg = senet.SEConfig(width=8)
    net = senet.SENet(20, torch.tensor(senet.static_channels(_static())), cfg)
    assert net.static.shape == (7, 70, 35)
    out = net(torch.tensor(past[:3]), torch.tensor([0, 6, 18]))
    assert out.shape == (3, 4, 70, 35) and float(out.abs().max()) == 0.0     # zero-initialised head
