"""Two-stage pipeline: linear base (ridge + hour-00 OLS) and a residual U-Net on top.

The U-Net is trained on out-of-fold base predictions, so it learns to correct the
errors the base makes on unseen days, not the (smaller) in-sample ones.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch

from . import data, features, linear
from .model import DownscaleNet

# Official metric denominators (RMSE of the climatology on the whole test set), from the
# competition's Evaluation page: score = 1 - mean_v(RMSE_v / DEN_v). Used to weigh the loss.
DEN = np.array([25.360, 2.0652, 2.6776, 2.0876], np.float32)


@dataclass
class Config:
    lags: tuple = (2, 1, 0, -1, -2)
    lam: float = 1e4
    oof_blocks: int = 6
    use_base: bool = True
    extra00: bool = False
    use_slope: bool = False
    wind_feats: bool = False       # nonlinear wind channels as net inputs (features.wind_channels)
    day_ctx: bool = False          # min / max / mean of the surrounding 24 h as extra coarse frames
    epochs: int = 40
    bs: int = 32
    lr: float = 2e-3
    wd: float = 1e-2
    wc: int = 64
    w: int = 48
    drop: float = 0.1
    n_map: int = 16
    ema: float = 0.998
    noise: float = 0.0
    aug_shift: float = 0.0         # random sub-cell shift of the GFS frames, in cells (0 = off)
    aug_tjit: float = 0.0          # random time shift of the window, in hours (0 = off)
    aug_fdrop: float = 0.0         # probability of replacing a non-central frame by the central one
    mixup: float = 0.0             # Beta(a, a) mixing of two samples of the same UTC hour; 0 = off
    tau_days: float | None = None  # recency weighting of the loss (see linear.recency_weights)
    amp: bool = True               # bfloat16 autocast on GPU
    out_scale: str = "var"         # scale of the net output: one per variable ("var"), per pixel
                                   # ("pixel") or per pixel and hour ("pixel_hour")
    scored_weight: float = 1.0
    rmse_loss: float = 0.0         # weight of a per-variable RMSE term on the normalised target (0 = the loss below only)
    arch: str | None = None        # timm backbone with public ImageNet weights as the fine encoder (pretrained.py)
    enc_lr_mult: float = 0.25      # learning rate of that backbone relative to `lr`
    ft_epochs: int = 0             # recency fine-tune after the fit: epochs on the newest samples (0 = off)
    ft_weeks: float = 3.0          # length of the newest window used by the fine-tune, in weeks
    ft_lr: float = 2e-4            # constant learning rate of the fine-tune
    ft_ema: float = 0.9            # EMA decay during the fine-tune (the main one is too slow for ~50 steps)
    den: tuple = field(default_factory=lambda: tuple(DEN.tolist()))
    seed: int = 0


def build_inputs(X: np.ndarray, times, cfg: Config) -> dict:
    """Windows and the interpolated t frame for a whole (unmasked) series.

    The first 4 channels are always the GFS variables; the linear models only read those.
    """
    if cfg.wind_feats:
        X = features.wind_channels(X, times)
    W = data.windows(X, times, cfg.lags)
    extra = ([X[data.same_day_frame(times)][:, None]] if cfg.extra00 else []) + \
            ([features.day_context(X, times)] if cfg.day_ctx else [])
    return {"W": np.concatenate([W] + extra, 1), "t": np.asarray(times), "i0": cfg.lags.index(0)}


def n_extra(cfg: Config) -> int:
    return int(cfg.extra00) + 3 * int(cfg.day_ctx)


def xi_of(inp: dict, static: dict) -> np.ndarray:
    return data.interp(inp["W"][:, inp["i0"], ..., :4], static)


def window_of(inp: dict, cfg: Config) -> np.ndarray:
    return inp["W"][:, :len(cfg.lags), ..., :4]


def oof_base(W, Xi, Y, times, cfg: Config) -> np.ndarray:
    """Base predictions for the fit set, each day predicted by a model that never saw it."""
    day = data.day_index(times)
    block = (day * cfg.oof_blocks // (day.max() + 1)).clip(max=cfg.oof_blocks - 1)
    out = np.empty_like(Y)
    for b in range(cfg.oof_blocks):
        m = block == b
        base = linear.fit_linear_base(W[~m], Xi[~m], Y[~m], times[~m], cfg.lam)
        out[m] = linear.predict_linear_base(base, W[m], Xi[m], times[m])
    return out


def fit_stage1(inp: dict, Y, static, cfg: Config) -> dict:
    """Fit the base on the whole fit set and compute its out-of-fold predictions."""
    W, Xi = window_of(inp, cfg), xi_of(inp, static)
    return {"base": linear.fit_linear_base(W, Xi, Y, inp["t"], cfg.lam),
            "oof": oof_base(W, Xi, Y, inp["t"], cfg)}


def predict_stage1(base: dict, inp: dict, static, cfg: Config) -> np.ndarray:
    return linear.predict_linear_base(base, window_of(inp, cfg), xi_of(inp, static), inp["t"])


def _tensors(inp, base_pred, stats, dev):
    W = inp["W"]
    h = torch.tensor(data.hour(inp["t"]), dtype=torch.long, device=dev)
    x = torch.tensor((W - stats["mu_x"]) / stats["sd_x"], device=dev)
    wind = torch.tensor(W[:, inp["i0"], :, :, 2:4], device=dev).permute(0, 3, 1, 2).contiguous()
    b = torch.tensor(base_pred, device=dev)
    bn = (b - torch.tensor(stats["yclim"], device=dev)[h]) / torch.tensor(stats["asd"], device=dev)
    return x, h, b, bn, wind


def make_model(cfg: Config, static: dict, dev: str, pretrained: bool = False) -> DownscaleNet:
    """`pretrained` loads the public ImageNet weights of `cfg.arch` (only needed before training)."""
    feats, _ = features.terrain_features(static)
    slope = torch.tensor(features.slope_vectors(static)) if cfg.use_slope else None
    kw = dict(wc=cfg.wc, w=cfg.w, n_map=cfg.n_map, drop=cfg.drop, use_base=cfg.use_base,
              n_extra=n_extra(cfg), n_ch=4 + features.N_WIND * int(cfg.wind_feats))
    args = (len(cfg.lags), torch.tensor(feats), torch.tensor(data.wrf_in_gfs_grid(static)), slope)
    if cfg.arch is None:
        return DownscaleNet(*args, **kw).to(dev)
    from .pretrained import PretrainedNet           # imported here: timm is only needed by these members
    return PretrainedNet(*args, arch=cfg.arch, pretrained=pretrained, **kw).to(dev)


def param_groups(model, cfg: Config) -> list[dict]:
    """Optimizer groups: a pretrained backbone trains at `enc_lr_mult` x lr, everything else at lr."""
    params = [p for p in model.parameters()]
    enc = {id(p) for p in model.encoder.parameters()} if cfg.arch is not None else set()
    if not enc:
        return [{"params": params, "lr": cfg.lr}]
    return [{"params": [p for p in params if id(p) in enc], "lr": cfg.lr * cfg.enc_lr_mult},
            {"params": [p for p in params if id(p) not in enc], "lr": cfg.lr}]


def batch_loss(out, tb, rsd_h, swb, den, rmse_loss: float = 0.0):
    """Sum over variables of RMSE_v / den_v in physical units (the metric); with `rmse_loss` = a > 0 it becomes
    a * mean_v sqrt(mse_v + 1e-6) on the normalised target + (1 - a) * that. Sample weights act inside the MSE."""
    w = swb[:, None, None, None]
    err = (out * rsd_h - tb) ** 2 * w                                  # physical units
    loss = (torch.sqrt(err.mean((0, 1, 2)) + 1e-8) / den).sum()
    if rmse_loss > 0:
        mse_v = ((out - tb / rsd_h) ** 2 * w).mean((0, 1, 2))
        loss = rmse_loss * torch.sqrt(mse_v + 1e-6).mean() + (1 - rmse_loss) * loss
    return loss


def fit_stage2(inp: dict, Y, oof, static, cfg: Config, log=None, on_epoch=None, sample_w=None) -> dict:
    """Train the residual U-Net on out-of-fold base predictions. Returns weights and statistics.

    `sample_w` (optional, length n) multiplies the per-sample loss weight, e.g. 0.5 for pseudo-labels.
    """
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    h_np = data.hour(inp["t"])
    yclim = data.climatology(Y, inp["t"])
    res = Y - oof
    if cfg.out_scale == "var":
        rsd_np = np.broadcast_to(res.std((0, 1, 2)), (24, 70, 35, 4))
    elif cfg.out_scale == "pixel":
        rsd_np = np.broadcast_to(res.std(0), (24, 70, 35, 4))
    else:                                                  # shrink the noisy per-hour estimate to the pixel one
        ph = np.stack([res[h_np == k].std(0) for k in range(24)])
        rsd_np = np.sqrt(0.5 * ph ** 2 + 0.5 * res.std(0) ** 2)
    floor = 0.05 * res.std((0, 1, 2))
    stats = {
        "mu_x": inp["W"].mean((0, 1, 2, 3)), "sd_x": inp["W"].std((0, 1, 2, 3)),
        "yclim": yclim, "asd": (Y - yclim[h_np]).std((0, 1, 2)),
        "rsd": np.maximum(rsd_np, floor).astype(np.float32),          # (24, 70, 35, 4)
    }
    x, h, b, bn, wind = _tensors(inp, oof, stats, dev)
    y = torch.tensor(Y, device=dev)
    rsd = torch.tensor(stats["rsd"], device=dev)             # indexed by hour -> (B, 70, 35, 4)
    den = torch.tensor(cfg.den, device=dev)
    sw = torch.where(h % data.SCORED_EVERY == 0, cfg.scored_weight, 1.0)
    sw = sw * torch.tensor(linear.recency_weights(inp["t"], cfg.tau_days), dtype=torch.float32, device=dev)
    if sample_w is not None:
        sw = sw * torch.tensor(np.asarray(sample_w), dtype=torch.float32, device=dev)
    order = torch.argsort(h, stable=True)                  # samples grouped by hour, to draw mixup partners
    start = torch.searchsorted(h[order], torch.arange(24, device=dev))
    count = torch.bincount(h, minlength=24)
    use_amp = cfg.amp and dev == "cuda"
    model = make_model(cfg, static, dev, pretrained=True)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    n = len(x)
    steps = cfg.epochs * int(np.ceil(n / cfg.bs))
    opt = torch.optim.AdamW(param_groups(model, cfg), lr=cfg.lr, weight_decay=cfg.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in opt.param_groups], total_steps=steps,
                                                pct_start=0.15)
    t0, step = time.time(), 0

    def run_epoch(idx, opt, sched, ema_decay):
        nonlocal step
        model.train()
        perm = idx[torch.tensor(rng.permutation(len(idx)), device=dev)]
        tot = 0.0
        for s in range(0, len(perm), cfg.bs):
            i = perm[s:s + cfg.bs]
            xb, bb, wb, tb, swb = x[i], bn[i], wind[i], y[i] - b[i], sw[i]
            if cfg.mixup > 0:
                j = order[start[h[i]] + (torch.rand(len(i), device=dev) * count[h[i]]).long()]
                a = torch.distributions.Beta(cfg.mixup, cfg.mixup).sample((len(i),)).to(dev)
                mix = lambda p, q: p * a.view(-1, *[1] * (p.dim() - 1)) + q * (1 - a).view(-1, *[1] * (p.dim() - 1))
                xb, bb, wb = mix(xb, x[j]), mix(bb, bn[j]), mix(wb, wind[j])
                tb, swb = mix(tb, y[j] - b[j]), mix(swb, sw[j])
            if cfg.noise > 0:
                xb = xb + cfg.noise * torch.randn_like(xb)
            if cfg.aug_shift > 0 or cfg.aug_tjit > 0 or cfg.aug_fdrop > 0:
                xb = augment(xb, cfg, inp["i0"], len(cfg.lags))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = model(xb, h[i], bb, wb)
            loss = batch_loss(out.float(), tb, rsd[h[i]], swb, den, cfg.rmse_loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
            step += 1
            decay = min(ema_decay, (1 + step) / (10 + step))
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm, 1 - decay)
            tot += loss.item() * len(i)
        return tot / len(perm)

    everyone = torch.arange(n, device=dev)
    for ep in range(cfg.epochs):
        loss_ep = run_epoch(everyone, opt, sched, cfg.ema)
        if on_epoch:
            on_epoch(ep, {"state": ema.state_dict(), "stats": stats}, loss_ep)
        if log and (ep % 10 == 9 or ep == cfg.epochs - 1):
            log(f"    epoch {ep + 1:3d} loss {loss_ep:.4f} ({time.time() - t0:.0f}s)")
    if cfg.ft_epochs > 0:                                  # recency fine-tune on the newest weeks of the fit window
        tt = pd.to_datetime(inp["t"], format="%Y%m%d%H")
        recent = torch.tensor(np.where(tt >= tt.max() - pd.Timedelta(weeks=cfg.ft_weeks))[0], device=dev)
        ft_opt = torch.optim.AdamW(model.parameters(), lr=cfg.ft_lr, weight_decay=cfg.wd)
        for ep in range(cfg.ft_epochs):
            loss_ep = run_epoch(recent, ft_opt, None, cfg.ft_ema)
            if log:
                log(f"    fine-tune {ep + 1} loss {loss_ep:.4f} on {len(recent)} samples")
    return {"state": {k: v.cpu() for k, v in ema.state_dict().items()}, "stats": stats}


@torch.no_grad()
def predict_stage2(net: dict, inp: dict, base_pred, static, cfg: Config) -> np.ndarray:
    """Final prediction in physical units: base + U-Net residual."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = make_model(cfg, static, dev)
    model.load_state_dict(net["state"])
    model.eval()
    x, h, b, bn, wind = _tensors(inp, base_pred, net["stats"], dev)
    rsd = torch.tensor(net["stats"]["rsd"], device=dev)
    out = [b[s:s + 128] + model(x[s:s + 128], h[s:s + 128], bn[s:s + 128], wind[s:s + 128]).float() * rsd[h[s:s + 128]]
           for s in range(0, len(x), 128)]
    return torch.cat(out).cpu().numpy()


def augment(xb: torch.Tensor, cfg: Config, i0: int, n_lags: int) -> torch.Tensor:
    """Light deformations of the normalised GFS frames (B, F, 17, 13, C); the target is untouched.

    They mimic what the coarse forecast gets wrong (position and timing of the features), so the
    net cannot rely on the exact cell or hour. The terrain and the WRF grid are never moved.
    """
    B = xb.shape[0]
    u = lambda amp, *shape: (torch.rand(B, *shape, device=xb.device) * 2 - 1) * amp
    if cfg.aug_shift > 0:
        for dim in (2, 3):                                 # north-south, then west-east
            a = u(cfg.aug_shift, 1, 1, 1, 1)
            first, last = xb.narrow(dim, 0, 1), xb.narrow(dim, xb.shape[dim] - 1, 1)
            fwd = torch.cat([xb.narrow(dim, 1, xb.shape[dim] - 1), last], dim)
            back = torch.cat([first, xb.narrow(dim, 0, xb.shape[dim] - 1)], dim)
            xb = xb + a.clamp(min=0) * (fwd - xb) + (-a).clamp(min=0) * (back - xb)
    if cfg.aug_tjit > 0:
        a = u(cfg.aug_tjit, 1, 1, 1, 1)
        w = xb[:, :n_lags]
        fwd = torch.cat([w[:, 1:], w[:, -1:]], 1)
        back = torch.cat([w[:, :1], w[:, :-1]], 1)
        xb = torch.cat([w + a.clamp(min=0) * (fwd - w) + (-a).clamp(min=0) * (back - w), xb[:, n_lags:]], 1)
    if cfg.aug_fdrop > 0:
        drop = torch.rand(B, n_lags, 1, 1, 1, device=xb.device) < cfg.aug_fdrop
        drop[:, i0] = False
        xb = torch.cat([torch.where(drop, xb[:, i0:i0 + 1], xb[:, :n_lags]), xb[:, n_lags:]], 1)
    return xb


def subset(inp: dict, mask) -> dict:
    return {"W": inp["W"][mask], "t": inp["t"][mask], "i0": inp["i0"]}
