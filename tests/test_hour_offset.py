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


def test_offset_corrects_only_temperature_at_the_morning_hours():
    pred, Y, t = _toy()
    off = ensemble.hour_offset(pred, Y, t)
    assert off.shape == (24, 4)
    np.testing.assert_allclose(off[12, 1], -ensemble.OFFSET_SHRINK * 0.5, atol=0.02)
    np.testing.assert_allclose(off[15, 1], -ensemble.OFFSET_SHRINK * 0.25, atol=0.02)
    mask = np.zeros((24, 4), bool)
    mask[list(ensemble.OFFSET_HOURS), 1] = True
    assert np.all(off[~mask] == 0)                         # hour 03 T and RH biases are left alone


def test_offset_survives_save_and_load_and_default_is_none(tmp_path):
    art = {"offset": np.arange(96, dtype=np.float32).reshape(24, 4)}
    ensemble._save_offset(art, str(tmp_path))
    np.testing.assert_array_equal(ensemble._load_offset(str(tmp_path)), art["offset"])
    ensemble._save_offset({}, str(tmp_path))
    assert ensemble._load_offset(str(tmp_path)) is None
