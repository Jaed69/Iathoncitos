import torch

from downscaling import pipeline


def _toy():
    g = torch.Generator().manual_seed(0)
    out, tb = torch.randn(6, 4, 3, 4, generator=g), torch.randn(6, 4, 3, 4, generator=g) * 3
    rsd, sw, den = torch.rand(6, 1, 1, 4, generator=g) + 0.5, torch.rand(6, generator=g) + 0.5, torch.tensor(pipeline.DEN)
    return out, tb, rsd, sw, den


def test_default_loss_is_the_physical_rmse_over_den_sum_unchanged():
    out, tb, rsd, sw, den = _toy()
    err = (out * rsd - tb) ** 2 * sw[:, None, None, None]
    ref = (torch.sqrt(err.mean((0, 1, 2)) + 1e-8) / den).sum()
    assert torch.equal(pipeline.batch_loss(out, tb, rsd, sw, den, 0.0), ref)


def test_mixed_loss_follows_the_formula_with_weights_inside_the_mse():
    out, tb, rsd, sw, den = _toy()
    a = 0.7
    err = (out * rsd - tb) ** 2 * sw[:, None, None, None]
    cur = (torch.sqrt(err.mean((0, 1, 2)) + 1e-8) / den).sum()
    mse_v = ((out - tb / rsd) ** 2 * sw[:, None, None, None]).mean((0, 1, 2))
    ref = a * torch.sqrt(mse_v + 1e-6).mean() + (1 - a) * cur
    assert torch.allclose(pipeline.batch_loss(out, tb, rsd, sw, den, a), ref, rtol=1e-5)
