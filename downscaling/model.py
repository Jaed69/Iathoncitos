"""Residual U-Net that corrects a linear base prediction on the WRF grid.

Flow: GFS window (coarse 17x13) -> coarse encoder with full-domain context ->
sampled at the WRF pixels -> concatenated with the interpolated GFS frames, the
terrain descriptors, a learned per-pixel map and the base prediction -> small
U-Net conditioned on the UTC hour (= WRF lead time) -> residual over the base.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FiLMBlock(nn.Module):
    """Two 3x3 convs with a residual connection, modulated by the hour embedding."""

    def __init__(self, cin: int, cout: int, emb: int, drop: float):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.n1, self.n2 = nn.GroupNorm(8, cout), nn.GroupNorm(8, cout)
        self.film = nn.Linear(emb, 2 * cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
        self.drop = nn.Dropout2d(drop)

    def forward(self, x, e):
        g, b = self.film(e)[..., None, None].chunk(2, 1)
        y = F.gelu(self.n1(self.c1(x)) * (1 + g) + b)
        y = self.drop(F.gelu(self.n2(self.c2(y))))
        return y + self.skip(x)


class DownscaleNet(nn.Module):
    def __init__(self, n_frames: int, static: torch.Tensor, grid: torch.Tensor, slope: torch.Tensor | None = None,
                 wc: int = 64, w: int = 64, emb: int = 32, n_map: int = 16, drop: float = 0.1,
                 use_base: bool = True, n_extra: int = 0, n_ch: int = 4):
        """static: (S, 70, 35) terrain features. grid: (70, 35, 2) WRF pixels in the GFS grid.

        slope: optional (2, 70, 35) terrain slope, used to build wind-over-terrain features.
        n_extra: extra coarse frames appended to the window (e.g. the 00 UTC frame of the day).
        n_ch: channels per coarse frame (4 GFS variables plus any derived channel).
        """
        super().__init__()
        self.register_buffer("static", static[None])
        self.register_buffer("grid", grid[None])
        self.register_buffer("slope", slope[None] if slope is not None else None)
        self.use_base = use_base
        cin_c = (n_frames + n_extra) * n_ch
        self.hour = nn.Embedding(24, emb)
        self.cblocks = nn.ModuleList([FiLMBlock(cin_c, wc, emb, drop), FiLMBlock(wc, wc, emb, drop),
                                      FiLMBlock(wc, wc, emb, drop)])
        self.map = nn.Parameter(torch.zeros(1, n_map, 70, 35))
        n_dyn = 2 if slope is not None else 0
        cin_f = wc + cin_c + static.shape[0] + n_map + (4 if use_base else 0) + n_dyn
        self.e1 = FiLMBlock(cin_f, w, emb, drop)
        self.e2 = FiLMBlock(w, 2 * w, emb, drop)
        self.e3 = FiLMBlock(2 * w, 4 * w, emb, drop)
        self.d2 = FiLMBlock(4 * w + 2 * w, 2 * w, emb, drop)
        self.d1 = FiLMBlock(2 * w + w, w, emb, drop)
        self.head = nn.Conv2d(w, 4, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, h, base=None, wind=None):
        """x: (B, F, 17, 13, n_ch) normalised GFS frames. h: (B,) UTC hour. base: (B, 70, 35, 4)
        normalised base prediction. wind: (B, 2, 17, 13) GFS wind at t in m/s (for terrain features).
        Returns the normalised residual (B, 70, 35, 4)."""
        B = x.shape[0]
        e = self.hour(h)
        xc = x.permute(0, 1, 4, 2, 3).reshape(B, -1, 17, 13)
        g = self.grid.expand(B, -1, -1, -1)
        f = xc
        for blk in self.cblocks:
            f = blk(f, e)
        parts = [F.grid_sample(f, g, align_corners=True), F.grid_sample(xc, g, align_corners=True),
                 self.static.expand(B, -1, -1, -1), self.map.expand(B, -1, -1, -1)]
        if self.use_base:
            parts.append(base.permute(0, 3, 1, 2))
        if self.slope is not None:
            wf = F.grid_sample(wind, g, align_corners=True)                 # (B, 2, 70, 35)
            up = (wf * self.slope).sum(1, keepdim=True)                     # upslope wind component
            cross = wf[:, :1] * self.slope[:, 1:] - wf[:, 1:] * self.slope[:, :1]
            parts += [up, cross]
        z = F.pad(torch.cat(parts, 1), (0, 1, 0, 2), mode="replicate")      # 70x35 -> 72x36
        s1 = self.e1(z, e)
        s2 = self.e2(F.avg_pool2d(s1, 2), e)
        s3 = self.e3(F.avg_pool2d(s2, 2), e)
        u2 = self.d2(torch.cat([F.interpolate(s3, scale_factor=2, mode="bilinear", align_corners=False), s2], 1), e)
        u1 = self.d1(torch.cat([F.interpolate(u2, scale_factor=2, mode="bilinear", align_corners=False), s1], 1), e)
        return self.head(u1)[:, :, :70, :35].permute(0, 2, 3, 1)
