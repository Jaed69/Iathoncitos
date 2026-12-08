"""U-Net member with a public ImageNet-pretrained encoder (timm), same inputs and residual formulation as `DownscaleNet`.

The coarse GFS encoder, the terrain/map/base channels and the hour FiLM conditioning are those of `model.DownscaleNet`
(so `local9` inputs work unchanged); only the 70x35 U-Net is replaced: the stacked channels are bilinearly resized to
`SIZE`, go through a pretrained backbone (first conv adapted to the channel count by timm) and a FiLM decoder with
skip connections; the output is resized back to 70x35. The head is zero-initialised (the net starts as the base).

BatchNorm layers of the backbone run with frozen statistics: `pipeline.fit_stage2` averages the weights with an EMA
that only touches parameters, not buffers, so running statistics would stay at their ImageNet values at inference.
Recipe members select this net with `pipeline.Config(arch=..., enc_lr_mult=...)`. `use(...)` is the hook of the
experiments (e20, e21): it swaps `pipeline.make_model` and the optimizer factories for the duration of a with-block.
"""
from __future__ import annotations

import contextlib
import os

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import pipeline
from .model import DownscaleNet, FiLMBlock

SIZE = (160, 96)        # backbone input for the 70x35 grid (multiple of 32)


class PretrainedNet(DownscaleNet):
    def __init__(self, n_frames, static, grid, slope=None, wc=64, w=48, emb=32, n_map=16, drop=0.1, use_base=True,
                 n_extra=0, n_ch=4, arch="resnet34", pretrained=True, freeze_stages=0):
        super().__init__(n_frames, static, grid, slope, wc=wc, w=w, emb=emb, n_map=n_map, drop=drop, use_base=use_base,
                         n_extra=n_extra, n_ch=n_ch)
        for name in ("e1", "e2", "e3", "d2", "d1", "head"):          # the FiLM U-Net this class replaces
            delattr(self, name)
        cin_f = wc + (n_frames + n_extra) * n_ch + static.shape[0] + n_map + (4 if use_base else 0) + (2 if slope is not None else 0)
        local = os.path.expanduser(f"~/.cache/e20_weights/{arch}.safetensors")     # manual copy of the hub file, if present
        kw = dict(pretrained_cfg_overlay=dict(file=local)) if pretrained and os.path.exists(local) else {}
        self.encoder = timm.create_model(arch, pretrained=pretrained, features_only=True, in_chans=cin_f, **kw)
        ch = self.encoder.feature_info.channels()
        dch = [min(max(8 * (c // 8), 8), 128) for c in ch]
        self.dec = nn.ModuleList([FiLMBlock((dch[i + 1] if i + 1 < len(ch) - 1 else ch[-1]) + ch[i], dch[i], emb, drop)
                                  for i in range(len(ch) - 1)])
        self.skip0 = nn.Conv2d(cin_f, w, 1)
        self.last = FiLMBlock(dch[0] + w, w, emb, drop)
        self.out = nn.Conv2d(w, 4, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.freeze(freeze_stages)

    def freeze(self, n: int):
        """Freeze the first n feature stages of the backbone (stage 0 = stem)."""
        if n <= 0:
            return
        names = list(self.encoder.feature_info.module_name())
        for pname, p in self.encoder.named_parameters():
            top = pname.split(".")[0]
            idx = [i for i, nm in enumerate(names) if nm.split(".")[0] == top]
            if (idx and idx[0] < n) or (not idx and top in ("conv1", "bn1", "stem", "act1", "stem_0", "stem_1")):
                p.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        for m in self.encoder.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()
        return self

    def forward(self, x, h, base=None, wind=None):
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
            wf = F.grid_sample(wind, g, align_corners=True)
            up = (wf * self.slope).sum(1, keepdim=True)
            cross = wf[:, :1] * self.slope[:, 1:] - wf[:, 1:] * self.slope[:, :1]
            parts += [up, cross]
        z = F.interpolate(torch.cat(parts, 1), size=SIZE, mode="bilinear", align_corners=False)
        feats = self.encoder(z)
        u = feats[-1]
        for i in range(len(feats) - 2, -1, -1):
            u = self.dec[i](torch.cat([F.interpolate(u, size=feats[i].shape[-2:], mode="bilinear", align_corners=False), feats[i]], 1), e)
        u = self.last(torch.cat([F.interpolate(u, size=SIZE, mode="bilinear", align_corners=False), self.skip0(z)], 1), e)
        return F.interpolate(self.out(u), size=(70, 35), mode="bilinear", align_corners=False).permute(0, 2, 3, 1)


@contextlib.contextmanager
def use(arch: str, freeze_stages: int = 0, enc_lr_mult: float = 0.25, pretrained: bool = True):
    """Make `pipeline.fit_stage2` / `predict_stage2` build a PretrainedNet and train its backbone at enc_lr_mult x lr."""
    orig_make, orig_adamw, orig_sched = pipeline.make_model, torch.optim.AdamW, torch.optim.lr_scheduler.OneCycleLR
    holder = {}

    def make(cfg, static, dev, pretrained=pretrained):
        net = orig_make(cfg, static, dev)               # DownscaleNet: reuse its terrain features / grid arguments
        m = PretrainedNet(len(cfg.lags), net.static[0].cpu(), net.grid[0].cpu(), None if net.slope is None else net.slope[0].cpu(),
                          wc=cfg.wc, w=cfg.w, n_map=cfg.n_map, drop=cfg.drop, use_base=cfg.use_base,
                          n_extra=pipeline.n_extra(cfg), n_ch=net.cblocks[0].c1.in_channels // (len(cfg.lags) + pipeline.n_extra(cfg)),
                          arch=arch, pretrained=pretrained, freeze_stages=freeze_stages).to(dev)
        holder["model"] = m
        return m

    def groups(params, lr):
        enc = {id(p) for p in holder["model"].encoder.parameters()}
        params = [p for p in params if p.requires_grad]
        return [{"params": [p for p in params if id(p) in enc], "mult": enc_lr_mult},
                {"params": [p for p in params if id(p) not in enc], "mult": 1.0}]

    def adamw(params, lr, weight_decay):
        gs = groups(list(params), lr)
        return orig_adamw([{**g, "lr": lr * g["mult"]} for g in gs], lr=lr, weight_decay=weight_decay)

    def onecycle(opt, max_lr, total_steps, pct_start):
        return orig_sched(opt, max_lr=[max_lr * g["mult"] for g in opt.param_groups], total_steps=total_steps, pct_start=pct_start)

    pipeline.make_model, torch.optim.AdamW, torch.optim.lr_scheduler.OneCycleLR = make, adamw, onecycle
    try:
        yield
    finally:
        pipeline.make_model, torch.optim.AdamW, torch.optim.lr_scheduler.OneCycleLR = orig_make, orig_adamw, orig_sched
