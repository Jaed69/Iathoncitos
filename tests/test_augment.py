import torch

from downscaling import pipeline


def _x():
    return torch.arange(2 * 5 * 17 * 13 * 4, dtype=torch.float32).reshape(2, 5, 17, 13, 4)


def test_augment_is_the_identity_when_every_amplitude_is_zero():
    x = _x()
    assert torch.equal(pipeline.augment(x, pipeline.Config(), 2, 5), x)


def test_shift_and_time_jitter_stay_within_the_range_of_the_neighbouring_values():
    torch.manual_seed(0)
    x = _x()
    out = pipeline.augment(x, pipeline.Config(aug_shift=0.3, aug_tjit=0.5), 2, 5)
    assert out.shape == x.shape and not torch.equal(out, x)
    assert out.min() >= x.min() and out.max() <= x.max()
    assert (out - x).abs().max() <= 0.3 * (13 * 4 + 4) + 0.5 * 17 * 13 * 4 + 1e-3   # one cell and one frame at most


def test_frame_dropout_never_touches_the_central_frame():
    torch.manual_seed(0)
    x = _x()
    out = pipeline.augment(x, pipeline.Config(aug_fdrop=1.0), 2, 5)
    assert torch.equal(out[:, 2], x[:, 2])
    assert all(torch.equal(out[:, f], x[:, 2]) for f in (0, 1, 3, 4))
