"""BatchNorm + squeeze-excite U-Net member, structurally different from the FiLM U-Net of `model.py`.

Differences by design: the GFS windows are bilinearly interpolated to the WRF grid and normalised globally per
channel (no coarse GFS encoder), the hour enters as constant harmonic planes (24 h and 12 h), the terrain gives
7 static channels (DEM, two gradients, slope, Laplacian, lat, lon), blocks are conv-BN-ReLU with squeeze-excite,
and the target is the residual over the hourly climatology. Loss: 0.7 * mean_v(RMSE_v / den_v) + 0.3 * mean_v(MSE_v / den_v^2).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import data, features
from .pipeline import DEN


@dataclass
class SEConfig:
    lags: tuple = (2, 1, 0, -1, -2)     # centred window; (6, 3, 2, 1, 0) = past only
    width: int = 64
    epochs: int = 30
    bs: int = 32
    lr: float = 2e-3
    wd: float = 1e-2
    drop: float = 0.1
    rmse_weight: float = 0.7
    seed: int = 0
    amp: bool = True
    den: tuple = field(default_factory=lambda: tuple(DEN.tolist()))


def inputs(X: np.ndarray, times, static: dict, lags) -> np.ndarray:
    """(n, len(lags) * 4, 70, 35) GFS window bilinearly interpolated to the WRF grid (row 0 = south, as the targets)."""
    win = data.windows(X, times, tuple(lags))                       # (n, L, 17, 13, 4), row 0 = north
    xi = data.interp(win, static)                                   # (n, L, 70, 35, 4)
    return np.ascontiguousarray(xi.transpose(0, 1, 4, 2, 3).reshape(len(X), -1, 70, 35))


def static_channels(static: dict) -> np.ndarray:
    """(7, 70, 35): DEM, dz/dx, dz/dy, slope, Laplacian, lat, lon (each z-scored)."""
    feats, names = features.terrain_features(static)
    f = dict(zip(names, feats))
    slope = np.hypot(f["dzdx"], f["dzdy"])
    slope = (slope - slope.mean()) / (slope.std() + 1e-8)
    return np.stack([f["dem"], f["dzdx"], f["dzdy"], slope, f["lap"], f["lat"], f["lon"]]).astype(np.float32)


class SEBlock(nn.Module):
    """conv-BN-ReLU x2 with a squeeze-excite gate and a residual 1x1 shortcut."""

    def __init__(self, cin: int, cout: int, drop: float = 0.0):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True),
                                  nn.Dropout2d(drop), nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout))
        self.se = nn.Sequential(nn.Linear(cout, max(cout // 8, 4)), nn.ReLU(True), nn.Linear(max(cout // 8, 4), cout), nn.Sigmoid())
        self.skip = nn.Conv2d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()

    def forward(self, x):
        y = self.body(x)
        y = y * self.se(y.mean((2, 3)))[:, :, None, None]
        return F.relu(y + self.skip(x))


class SENet(nn.Module):
    def __init__(self, n_in: int, static: torch.Tensor, cfg: SEConfig):
        """n_in: window channels; static: (7, 70, 35) terrain channels."""
        super().__init__()
        w = cfg.width
        self.register_buffer("static", static)
        cin = n_in + 4 + static.shape[0]
        self.e1, self.e2, self.e3 = SEBlock(cin, w, cfg.drop), SEBlock(w, 2 * w, cfg.drop), SEBlock(2 * w, 4 * w, cfg.drop)
        self.d2, self.d1 = SEBlock(4 * w + 2 * w, 2 * w, cfg.drop), SEBlock(2 * w + w, w, cfg.drop)
        self.head = nn.Conv2d(w, 4, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor, hour: torch.Tensor) -> torch.Tensor:
        """x: (B, n_in, 70, 35) normalised window; hour: (B,) UTC hour. Returns the normalised residual (B, 4, 70, 35)."""
        B = x.shape[0]
        a = 2 * torch.pi * hour.float()[:, None] / torch.tensor([24.0, 24.0, 12.0, 12.0], device=x.device)
        h = torch.where(torch.arange(4, device=x.device) % 2 == 0, torch.sin(a), torch.cos(a))
        z = torch.cat([x, h[:, :, None, None].expand(-1, -1, 70, 35), self.static.expand(B, -1, -1, -1)], 1)
        z = F.pad(z, (0, 1, 0, 2), mode="replicate")                # 70x35 -> 72x36, divisible by 4
        s1 = self.e1(z)
        s2 = self.e2(F.max_pool2d(s1, 2))
        s3 = self.e3(F.max_pool2d(s2, 2))
        u2 = self.d2(torch.cat([F.interpolate(s3, scale_factor=2, mode="bilinear", align_corners=False), s2], 1))
        u1 = self.d1(torch.cat([F.interpolate(u2, scale_factor=2, mode="bilinear", align_corners=False), s1], 1))
        return self.head(u1)[:, :, :70, :35]


def fit(inp: np.ndarray, Y: np.ndarray, times, clim: np.ndarray, static: dict, cfg: SEConfig, log=None) -> dict:
    """inp (n, C, 70, 35) from `inputs`, Y (n, 70, 35, 4), clim (24, 70, 35, 4) hourly climatology of the fit set."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    h = data.hour(times)
    res = (Y - clim[h]).transpose(0, 3, 1, 2)                                   # (n, 4, 70, 35)
    stats = {"mu": inp.mean((0, 2, 3), keepdims=True)[0], "sd": inp.std((0, 2, 3), keepdims=True)[0] + 1e-6,
             "rsd": res.std((0, 2, 3)), "clim": clim}
    model = SENet(inp.shape[1], torch.tensor(static_channels(static)), cfg).to(dev)
    rsd, den = (torch.tensor(a, device=dev) for a in (stats["rsd"], np.asarray(cfg.den, np.float32)))
    n = len(inp)
    steps = cfg.epochs * int(np.ceil(n / cfg.bs))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=steps, pct_start=0.15)
    use_amp = cfg.amp and dev == "cuda"
    t0 = time.time()
    for ep in range(cfg.epochs):
        model.train()
        perm = rng.permutation(n)
        tot = 0.0
        for s in range(0, n, cfg.bs):
            i = np.sort(perm[s:s + cfg.bs])
            if len(i) < 2:
                continue
            x = torch.tensor((inp[i] - stats["mu"]) / stats["sd"], device=dev)
            r, hb = torch.tensor(res[i], device=dev), torch.tensor(h[i], device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = model(x, hb)
            e = (out.float() * rsd[None, :, None, None] - r) / den[None, :, None, None]
            mse = (e ** 2).mean((0, 2, 3))                                      # per variable, normalised
            loss = cfg.rmse_weight * torch.sqrt(mse + 1e-8).mean() + (1 - cfg.rmse_weight) * mse.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(i)
        if log and (ep % 10 == 9 or ep == cfg.epochs - 1):
            log(f"    epoch {ep + 1:3d} loss {tot / n:.4f} ({time.time() - t0:.0f}s)")
    return {"state": {k: v.cpu() for k, v in model.state_dict().items()}, "stats": stats, "cfg": cfg}


@torch.no_grad()
def predict(net: dict, inp: np.ndarray, times, static: dict) -> np.ndarray:
    """(n, 70, 35, 4) in physical units: hourly climatology + residual."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    st, cfg = net["stats"], net["cfg"]
    model = SENet(inp.shape[1], torch.tensor(static_channels(static)), cfg).to(dev)
    model.load_state_dict(net["state"])
    model.eval()
    h = data.hour(times)
    rsd = torch.tensor(st["rsd"], device=dev)
    out = []
    for s in range(0, len(inp), 64):
        x = torch.tensor((inp[s:s + 64] - st["mu"]) / st["sd"], device=dev)
        out.append((model(x, torch.tensor(h[s:s + 64], device=dev)).float() * rsd[None, :, None, None]).permute(0, 2, 3, 1).cpu().numpy())
    return np.concatenate(out) + st["clim"][h]
