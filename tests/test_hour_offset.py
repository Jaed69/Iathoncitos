import numpy as np
import pandas as pd

from downscaling import data, ensemble


def _toy():
    t = pd.date_range("2024-06-16 00", periods=24 * 10, freq="h").strftime("%Y%m%d%H").to_numpy()
    rng = np.random.default_rng(0)
    Y = rng.normal(size=(len(t), 70, 35, 4)).astype(np.float32)
    bias = np.zeros((24, 4), np.float32)
    bias[12, 1], bias[15, 1], bias[3, 1], bias[12, 0] = 0.5, 0.25, 0.4, 2.0
    return Y + bias[data.hour(t)][:, None, None, :], Y, t


def test_offset_corrects_rh_and_t_per_hour_but_not_hour_00_or_wind():
    pred, Y, t = _toy()
    pred = pred.copy()
    pred[data.hour(t) == 0, ..., 1] += 1.0                 # hour-00 bias must be ignored
    pred[..., 2] += 0.7                                    # wind bias must be ignored
    off = ensemble.hour_offset(pred, Y, t)
    assert off.shape == (24, 4)
    s = ensemble.OFFSET_SHRINK
    np.testing.assert_allclose(off[12, 1], -s * 0.5, atol=0.02)
    np.testing.assert_allclose(off[15, 1], -s * 0.25, atol=0.02)
    np.testing.assert_allclose(off[3, 1], -s * 0.4, atol=0.02)
    np.testing.assert_allclose(off[12, 0], -s * 2.0, atol=0.02)
    assert np.all(off[0] == 0) and np.all(off[:, 2:] == 0)
    np.testing.assert_allclose(off[5], 0, atol=0.02)       # an unbiased hour gets (almost) nothing


def test_offset_survives_save_and_load_and_default_is_none(tmp_path):
    art = {"offset": np.arange(96, dtype=np.float32).reshape(24, 4)}
    ensemble._save_offset(art, str(tmp_path))
    np.testing.assert_array_equal(ensemble._load_offset(str(tmp_path)), art["offset"])
    ensemble._save_offset({}, str(tmp_path))
    assert ensemble._load_offset(str(tmp_path)) is None
