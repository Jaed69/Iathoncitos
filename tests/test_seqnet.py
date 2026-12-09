import numpy as np
import pytest
import torch

from downscaling import data, features, seqnet


def _times(days=3):
    return np.array([f"202406{d:02d}{h:02d}" for d in range(1, days + 1) for h in range(24)])


def _series(days=3):
    t = _times(days)
    X = np.arange(len(t), dtype=np.float32)[:, None, None, None] * np.ones((1, 17, 13, 4), np.float32)
    return X, t


def test_day_frames_cover_18utc_before_to_06utc_after_and_map_each_hour_to_its_slot():
    X, t = _series()
    frames, slot = seqnet.day_frames(X, t)
    assert frames.shape == (3, seqnet.N_FRAMES, 17, 13, 4) and seqnet.N_FRAMES == 37
    assert np.array_equal(slot, np.arange(len(t)))
    assert frames[1, seqnet.BACK, 0, 0, 0] == 24                 # frame 6 of day 2 is 00 UTC of day 2
    assert frames[1, 0, 0, 0, 0] == 18 and frames[1, -1, 0, 0, 0] == 24 + 30
    assert frames[0, 0, 0, 0, 0] == 0                            # before the series: falls back to the anchor frame
    assert frames[2, -1, 0, 0, 0] == 71                          # after the series: nearest available frame on that side


def test_day_frames_reuse_the_nearest_frame_when_an_hour_is_missing():
    X, t = _series()
    keep = t != "2024060205"
    frames, slot = seqnet.day_frames(X[keep], t[keep])
    assert frames[1, seqnet.BACK + 5, 0, 0, 0] == 4 + 24         # the previous hour stands in for the gap
    assert len(slot) == 71 and slot[-1] == 71                   # slots keep the (day, hour) position despite the gap


@pytest.mark.parametrize("tmix", ["coarse", "bottleneck", "all"])
def test_seqnet_returns_one_residual_map_per_hour_of_the_day_and_starts_at_zero(tmix):
    static = {"dem": np.random.rand(70, 35), "wrf_lats": np.linspace(0, 1, 70), "wrf_lons": np.linspace(0, 1, 35),
              "gfs_lats": np.linspace(1, 0, 17), "gfs_lons": np.linspace(0, 1, 13)}
    feats, _ = features.terrain_features(static)
    net = seqnet.SeqNet(torch.tensor(feats), torch.tensor(data.wrf_in_gfs_grid(static)),
                        seqnet.SeqConfig(tmix=tmix, wc=16, w=8))
    out = net(torch.randn(2, seqnet.N_FRAMES, 17, 13, 4), torch.randn(2, 24, 70, 35, 4))
    assert out.shape == (2, 24, 70, 35, 4) and torch.count_nonzero(out) == 0
