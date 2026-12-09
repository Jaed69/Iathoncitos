"""Run-level sequence net: one sample is one UTC day (one WRF run), the output its 24 hourly maps.

The WRF run is re-initialised from GFS every day at 00 UTC, so its errors are coherent along the
run. Instead of predicting every hour from a short window, this net reads the whole GFS sequence
of the day plus a margin (18 UTC of the previous day .. 06 UTC of the next one), encodes every
frame with one 2D encoder shared across time, mixes the time axis with dilated 1D convolutions
(per spatial position) and decodes the 24 hours with the FiLM U-Net of `model.py`. Like the
`local` nets, it predicts the residual over a per-pixel base (climatology + OLS).
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import data, features
from .model import FiLMBlock
from .pipeline import DEN

BACK, AHEAD = 6, 30                    # frames before 00 UTC and after it: 18 UTC .. 06 UTC next day
N_FRAMES = BACK + AHEAD + 1


@dataclass
class SeqConfig:
    tmix: str = "bottleneck"           # time mixing: "coarse" (GFS features only), "bottleneck" (+ U-Net bottom), "all"
    lags: tuple = (2, 1, 0, -1, -2)    # raw GFS frames around each output hour fed to the fine decoder
    wc: int = 48
    w: int = 48
    emb: int = 32
    n_map: int = 16
    drop: float = 0.1
    epochs: int = 60
    bs: int = 4                        # days per step (x24 hourly maps)
    lr: float = 2e-3
    wd: float = 1e-2
    ema: float = 0.998
    noise: float = 0.0
    scored_weight: float = 1.0
    amp: bool = True
    seed: int = 0
    den: tuple = field(default_factory=lambda: tuple(DEN.tolist()))


def day_frames(X: np.ndarray, times) -> tuple[np.ndarray, np.ndarray]:
    """(days, N_FRAMES, 17, 13, 4) GFS frames of each UTC day and the (day * 24 + hour) slot of every sample.

    Built with `data.windows` anchored on the 00 UTC sample of each day, so a missing hour is
    replaced exactly as in the hourly windows. Every day must have its 00 UTC sample.
    """
    times = np.asarray(times)
    day, h = data.day_index(times), data.hour(times)
    anchor = np.where(h == 0)[0]
    if len(anchor) != day.max() + 1:
        raise ValueError("every UTC day needs a 00 UTC sample")
    frames = data.windows(X, times, tuple(range(BACK, -AHEAD - 1, -1)))[anchor]
    return frames, day * 24 + h


def to_days(A: np.ndarray, slot: np.ndarray, n_days: int) -> np.ndarray:
    """Scatter per-sample arrays (n, ...) into (n_days, 24, ...) by slot (zeros where a sample is absent)."""
    out = np.zeros((n_days * 24,) + A.shape[1:], A.dtype)
    out[slot] = A
    return out.reshape((n_days, 24) + A.shape[1:])


class TMix(nn.Module):
    """Dilated residual 1D convolutions over time, applied at every spatial position, plus a run-level context."""

    def __init__(self, c: int, dilations=(1, 2, 4)):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv1d(c, c, 3, padding=d, dilation=d) for d in dilations])
        self.norms = nn.ModuleList([nn.GroupNorm(8, c) for _ in dilations])
        self.proj = nn.ModuleList([nn.Conv1d(c, c, 1) for _ in dilations])
        self.ctx = nn.Linear(c, c)
        for m in (*self.proj, self.ctx):                   # identity at initialisation
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, T: int) -> torch.Tensor:
        """x: (B * T, C, H, W) with time inside each sample's block -> same shape."""
        BT, C, H, W = x.shape
        z = x.view(BT // T, T, C, H, W).permute(0, 3, 4, 2, 1).reshape(-1, C, T)
        for conv, norm, proj in zip(self.convs, self.norms, self.proj):
            z = z + proj(F.gelu(norm(conv(z))))
        z = z + self.ctx(z.mean(-1))[..., None]
        return z.view(BT // T, H, W, C, T).permute(0, 4, 3, 1, 2).reshape(BT, C, H, W)


class SeqNet(nn.Module):
    def __init__(self, static: torch.Tensor, grid: torch.Tensor, cfg: SeqConfig):
        """static: (S, 70, 35) terrain features. grid: (70, 35, 2) WRF pixels in the GFS grid."""
        super().__init__()
        self.cfg = cfg
        w, wc, emb = cfg.w, cfg.wc, cfg.emb
        self.register_buffer("static", static[None])
        self.register_buffer("grid", grid[None])
        self.register_buffer("frame_hour", (torch.arange(N_FRAMES) - BACK) % 24)
        self.register_buffer("idx", BACK + torch.arange(24)[:, None] - torch.tensor(cfg.lags)[None])     # (24, L)
        self.hour = nn.Embedding(24, emb)
        self.fhour = nn.Embedding(24, emb)
        self.cblocks = nn.ModuleList([FiLMBlock(4, wc, emb, cfg.drop), FiLMBlock(wc, wc, emb, cfg.drop),
                                      FiLMBlock(wc, wc, emb, cfg.drop)])
        self.ctmix = TMix(wc)
        self.map = nn.Parameter(torch.zeros(1, cfg.n_map, 70, 35))
        cin = wc + 4 * len(cfg.lags) + static.shape[0] + cfg.n_map + 4
        self.e1 = FiLMBlock(cin, w, emb, cfg.drop)
        self.e2 = FiLMBlock(w, 2 * w, emb, cfg.drop)
        self.e3 = FiLMBlock(2 * w, 4 * w, emb, cfg.drop)
        self.d2 = FiLMBlock(4 * w + 2 * w, 2 * w, emb, cfg.drop)
        self.d1 = FiLMBlock(2 * w + w, w, emb, cfg.drop)
        self.t1 = TMix(w) if cfg.tmix == "all" else None
        self.t2 = TMix(2 * w) if cfg.tmix == "all" else None
        self.t3 = TMix(4 * w) if cfg.tmix in ("bottleneck", "all") else None
        self.head = nn.Conv2d(w, 4, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
        """x: (B, N_FRAMES, 17, 13, 4) normalised GFS. base: (B, 24, 70, 35, 4) normalised base.
        Returns the normalised residual (B, 24, 70, 35, 4)."""
        B, T = x.shape[0], 24
        xc = x.permute(0, 1, 4, 2, 3).reshape(B * N_FRAMES, 4, 17, 13)
        ef = self.fhour(self.frame_hour).repeat(B, 1)
        f = xc
        for blk in self.cblocks:
            f = blk(f, ef)
        f = self.ctmix(f, N_FRAMES)
        f = f.view(B, N_FRAMES, -1, 17, 13)[:, BACK:BACK + T].reshape(B * T, -1, 17, 13)
        g = self.grid.expand(B * T, -1, -1, -1)
        xi = F.grid_sample(xc, self.grid.expand(B * N_FRAMES, -1, -1, -1), align_corners=True)
        xi = xi.view(B, N_FRAMES, 4, 70, 35)[:, self.idx]                       # (B, 24, L, 4, 70, 35)
        parts = [F.grid_sample(f, g, align_corners=True), xi.reshape(B * T, -1, 70, 35),
                 self.static.expand(B * T, -1, -1, -1), self.map.expand(B * T, -1, -1, -1),
                 base.reshape(B * T, 70, 35, 4).permute(0, 3, 1, 2)]
        e = self.hour(torch.arange(T, device=x.device)).repeat(B, 1)
        z = F.pad(torch.cat(parts, 1), (0, 1, 0, 2), mode="replicate")           # 70x35 -> 72x36
        s1 = self.e1(z, e)
        if self.t1 is not None:
            s1 = self.t1(s1, T)
        s2 = self.e2(F.avg_pool2d(s1, 2), e)
        if self.t2 is not None:
            s2 = self.t2(s2, T)
        s3 = self.e3(F.avg_pool2d(s2, 2), e)
        if self.t3 is not None:
            s3 = self.t3(s3, T)
        u2 = self.d2(torch.cat([F.interpolate(s3, scale_factor=2, mode="bilinear", align_corners=False), s2], 1), e)
        u1 = self.d1(torch.cat([F.interpolate(u2, scale_factor=2, mode="bilinear", align_corners=False), s1], 1), e)
        out = self.head(u1)[:, :, :70, :35]
        return out.view(B, T, 4, 70, 35).permute(0, 1, 3, 4, 2)


def make_model(static: dict, cfg: SeqConfig, dev: str) -> SeqNet:
    feats, _ = features.terrain_features(static)
    return SeqNet(torch.tensor(feats), torch.tensor(data.wrf_in_gfs_grid(static)), cfg).to(dev)


def fit(frames, Y, base, mask, yclim, static, cfg: SeqConfig, log=None) -> dict:
    """Train on days. frames (D, N_FRAMES, 17, 13, 4); Y and base (D, 24, 70, 35, 4); mask (D, 24) = hours that
    count in the loss; yclim (24, 70, 35, 4) hourly climatology of the fit set. Loss: the normalised RMSE of
    `pipeline.fit_stage2` (physical units / official denominator), computed per variable over the day batch."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    used = mask.any(1)
    frames, Y, base, mask = frames[used], Y[used], base[used], mask[used]
    stats = {"mu_x": frames.mean((0, 1, 2, 3)), "sd_x": frames.std((0, 1, 2, 3)), "yclim": yclim,
             "asd": (Y - yclim[None])[mask].std((0, 1, 2)), "rsd": (Y - base)[mask].std((0, 1, 2))}
    x, b, y, m = (torch.tensor(a, device=dev) for a in ((frames - stats["mu_x"]) / stats["sd_x"], base, Y, mask))
    bn = (b - torch.tensor(yclim, device=dev)[None]) / torch.tensor(stats["asd"], device=dev)
    rsd, den = torch.tensor(stats["rsd"], device=dev), torch.tensor(cfg.den, device=dev)
    wt = m.float() * torch.where(torch.arange(24, device=dev) % data.SCORED_EVERY == 0, cfg.scored_weight, 1.0)
    use_amp = cfg.amp and dev == "cuda"
    model = make_model(static, cfg, dev)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    n = len(x)
    steps = cfg.epochs * int(np.ceil(n / cfg.bs))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=steps, pct_start=0.15)
    t0, step = time.time(), 0
    for ep in range(cfg.epochs):
        model.train()
        perm = torch.tensor(rng.permutation(n), device=dev)
        tot = 0.0
        for s in range(0, n, cfg.bs):
            i = perm[s:s + cfg.bs]
            xb = x[i] + cfg.noise * torch.randn_like(x[i]) if cfg.noise > 0 else x[i]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = model(xb, bn[i])
            err = (out.float() * rsd - (y[i] - b[i])) ** 2 * wt[i][..., None, None, None]
            mse = err.sum((0, 1, 2, 3)) / (wt[i].sum() * 70 * 35 + 1e-8)
            loss = (torch.sqrt(mse + 1e-8) / den).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            decay = min(cfg.ema, (1 + step) / (10 + step))
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.lerp_(pm, 1 - decay)
            tot += loss.item() * len(i)
        if log and (ep % 10 == 9 or ep == cfg.epochs - 1):
            log(f"    epoch {ep + 1:3d} loss {tot / n:.4f} ({time.time() - t0:.0f}s)")
    return {"state": {k: v.cpu() for k, v in ema.state_dict().items()}, "stats": stats}


@torch.no_grad()
def predict(net: dict, frames, base, static, cfg: SeqConfig) -> np.ndarray:
    """(D, 24, 70, 35, 4) in physical units: base + residual."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = make_model(static, cfg, dev)
    model.load_state_dict(net["state"])
    model.eval()
    st = net["stats"]
    yclim, asd, rsd = (torch.tensor(st[k], device=dev) for k in ("yclim", "asd", "rsd"))
    out = []
    for s in range(0, len(frames), 4):
        x = torch.tensor((frames[s:s + 4] - st["mu_x"]) / st["sd_x"], device=dev)
        b = torch.tensor(base[s:s + 4], device=dev)
        out.append(b + model(x, (b - yclim[None]) / asd).float() * rsd)
    return torch.cat(out).cpu().numpy()
