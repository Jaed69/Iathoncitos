"""The final model: linear base + an ensemble of stand-alone U-Nets, blended per variable.

Members
- ridge: multi-output ridge on the 5-frame GFS window (global, linear, low variance). U and V
  come from a second ridge that also sees the nonlinear wind channels (features.wind_channels).
- nets: U-Nets that correct a simple base ("clim" = hourly climatology, "local" = climatology +
  per-pixel OLS on the interpolated GFS). Several seeds are averaged: the seed variance is large.
  Seven of them use a public ImageNet-pretrained backbone as encoder, for error diversity.
- hour 00 UTC always comes from the per-pixel OLS (it is the WRF initial condition).

The same `predict` is used for the Kaggle submission and by the product (live GFS from Open-Meteo).
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict

import numpy as np
import torch

from . import data, features, linear, pipeline

RIDGE_RANK = 600        # the ridge coefficient matrix is stored as a truncated SVD (173 MB -> 34 MB)
# Weight of the ridge against the net ensemble for RH, T, U, V, chosen on the temporal folds.
RIDGE_WEIGHT = (0.4, 0.6, 0.35, 0.3)
WIND_RANK = 300         # rank of the stored wind ridge (13 channels -> a 14365 x 4900 matrix)
WIND_LAM = 3.25e4       # ridge penalty of the wind ridge: the base 1e4 scaled by its channels (13 / 4)
# Recency weighting of both ridges, exp(-age / tau): the test (July) continues the drift toward the dry
# season, and newer samples describe it better. Paired gain +0.003 on both June folds, public +0.0036.
# The hour-00 OLS and the net bases stay unweighted (weighting them was flat on the folds).
RIDGE_TAU = 40.0
# Per-hour offsets of RH and T. The GFS -> WRF relation drifts toward the dry season: a model fitted on
# earlier months comes out too dry and too warm on the following weeks (worst on the sunrise ramp, 12 UTC,
# because sunrise gets later toward the solstice). The offset is minus the mean bias per UTC hour of a forward
# validation (fit before Jun 16, predict Jun 16-30), shrunk. Hour 00 (the WRF initial condition) and the
# wind are left alone: their biases do not transfer between folds. Forward on the folds (Jun 1-15 -> Jun 16-30):
# +0.0035; public 0.50817 -> 0.51145. A correction that also depends on the GFS state scored better on the
# folds but worse on the public leaderboard (0.50991): it extrapolates badly, so the offsets stay constant.
# Hour 00 (the WRF initial condition): ridge of the residual of the per-pixel OLS on the whole GFS frame,
# penalty relative to the mean Gram diagonal. Hour-00 normalised RMSE 0.143 -> 0.131 (jun1), 0.125 -> 0.109 (jun2).
RES00_LAM = 1.0
OFFSET_VARS = (0, 1)
OFFSET_SHRINK = 0.8
L5, L9 = (2, 1, 0, -1, -2), (4, 3, 2, 1, 0, -1, -2, -3, -4)
RECIPE = [
    # (name, base, config overrides, seeds). Members differ in their inputs, not only in the seed:
    # the errors of two seeds of one net correlate ~0.93, so extra seeds add little.
    ("local5", "local", dict(lags=L5), (0,)),
    ("local5wf", "local", dict(lags=L5, wind_feats=True), (1,)),
    ("local5day", "local", dict(lags=L5, day_ctx=True), (2,)),
    ("local9", "local", dict(lags=L9), (0, 2)),
    ("clim9", "clim", dict(lags=L9, use_base=False), (0,)),
    ("clim9wf", "clim", dict(lags=L9, use_base=False, wind_feats=True), (1,)),
    # Fine encoder = a public ImageNet-pretrained backbone (pretrained.py). Weaker alone than local9, but their
    # errors correlate 0.88-0.93 with the other nets (0.95 among those): +0.0014 / +0.0029 on the June folds.
    ("cnx9", "local", dict(lags=L9, arch="convnext_nano"), (0, 1)),
    ("cnx9wf", "local", dict(lags=L9, arch="convnext_nano", wind_feats=True), (0,)),
    ("reg9", "local", dict(lags=L9, arch="regnety_016"), (0, 1)),
    # Two more backbone families, plus one scratch seed dropped: +0.0008 / +0.0015 over the 12 nets above.
    ("r26d9", "local", dict(lags=L9, arch="resnet26d"), (0,)),
    ("cnxt9", "local", dict(lags=L9, arch="convnext_tiny"), (0,)),
]
NET_DEFAULTS = dict(epochs=20)


def member_config(over: dict, seed: int = 0) -> pipeline.Config:
    return pipeline.Config(seed=seed, **{**NET_DEFAULTS, **over})


def _base_for(kind: str, linear_art: dict, inp: dict, static: dict) -> np.ndarray:
    if kind == "clim":
        return linear_art["yclim"][data.hour(inp["t"])]
    return linear.predict_local_base(linear_art["local"], pipeline.xi_of(inp, static), inp["t"])


def _wind_window(X, times) -> np.ndarray:
    return data.windows(features.wind_channels(X, times), times, pipeline.Config().lags)


def fit(X, Y, times, static, recipe=RECIPE, log=print, wind_ridge: bool = True,
        ridge_tau: float | None = RIDGE_TAU) -> dict:
    """Train every member on (X, Y). Returns the artifacts needed by `predict`."""
    cfg5 = pipeline.Config()
    inp5 = pipeline.build_inputs(X, times, cfg5)
    xi = pipeline.xi_of(inp5, static)
    art = {
        "ridge": linear.fit_linear_base(pipeline.window_of(inp5, cfg5), xi, Y, times, cfg5.lam, tau_days=ridge_tau,
                                        res00_lam=RES00_LAM),
        "local": linear.fit_local_base(xi, Y, times),
        "yclim": data.climatology(Y, times),
        "static": static,
        "nets": [],
    }
    if wind_ridge:
        art["ridge_uv"] = linear.fit_ridge(_wind_window(X, times), Y[..., 2:], times, WIND_LAM,
                                           linear.recency_weights(times, ridge_tau))
    for name, kind, over, seeds in recipe:
        cfg = member_config(over)
        inp = pipeline.build_inputs(X, times, cfg)
        base = _base_for(kind, art, inp, static)
        for seed in seeds:
            cfg.seed = seed
            net = pipeline.fit_stage2(inp, Y, base, static, cfg)
            art["nets"].append({"name": name, "base": kind, "config": over, "seed": seed, **net})
            log(f"trained {name} seed {seed}")
    return art


def predict(art: dict, X, times, static=None, ridge_weight=RIDGE_WEIGHT, parts: bool = False):
    """X: (n, 17, 13, 4) hourly GFS sequence with its UTC times. Returns (n, 70, 35, 4).

    Frames should be consecutive hours: each prediction uses the frames from t-4 to t+4 that are
    present (a missing neighbour falls back to the nearest available frame). `static` defaults to
    the grid and relief stored with the model.
    """
    static = static or art["static"]
    times = np.asarray(times)
    h = data.hour(times)
    cfg5 = pipeline.Config()
    inp5 = pipeline.build_inputs(X, times, cfg5)
    ridge = linear.predict_linear_base(art["ridge"], pipeline.window_of(inp5, cfg5), pipeline.xi_of(inp5, static), times)
    if art.get("ridge_uv") is not None:                    # hour 00 keeps the per-pixel OLS
        ridge[h != 0, ..., 2:] = linear.predict_ridge(art["ridge_uv"], _wind_window(X, times), times)[h != 0]
    inputs, preds = {}, []
    for net in art["nets"]:
        cfg = member_config(net["config"], net["seed"])
        key = (cfg.lags, cfg.wind_feats, cfg.day_ctx)
        if key not in inputs:
            inputs[key] = pipeline.build_inputs(X, times, cfg)
        inp = inputs[key]
        preds.append(pipeline.predict_stage2(net, inp, _base_for(net["base"], art, inp, static), static, cfg))
    nets = np.mean(preds, 0)
    w = np.asarray(ridge_weight, np.float32)
    out = w * ridge + (1 - w) * nets
    out[h == 0] = ridge[h == 0]                            # hour 00: per-pixel OLS on the interpolated GFS
    if art.get("offset") is not None:
        out = out + np.asarray(art["offset"], np.float32)[h][:, None, None, :]
        out[..., 0] = np.clip(out[..., 0], 0, 100)
    out[..., 0] = np.clip(out[..., 0], 0, 100)
    return (out, ridge, nets) if parts else out


def hour_offset(pred: np.ndarray, Y: np.ndarray, times) -> np.ndarray:
    """(24, 4) additive correction: minus the shrunk mean bias per UTC hour of OFFSET_VARS; zero at hour 00.

    `pred` must be an honest forward prediction of `Y` (a model fitted only on earlier data).
    """
    h = data.hour(times)
    off = np.zeros((24, 4), np.float32)
    for k in range(1, 24):
        if (h == k).any():
            bias = (pred[h == k] - Y[h == k]).mean((0, 1, 2))
            off[k, list(OFFSET_VARS)] = -OFFSET_SHRINK * bias[list(OFFSET_VARS)]
    return off


def _save_offset(art: dict, folder: str) -> None:
    off = art.get("offset")
    json.dump({"offset": None if off is None else np.asarray(off).tolist()},
              open(os.path.join(folder, "offset.json"), "w"))


def _load_offset(folder: str):
    path = os.path.join(folder, "offset.json")
    off = json.load(open(path))["offset"] if os.path.exists(path) else None
    return None if off is None else np.asarray(off, np.float32)


def _expand_ridge(z, prefix: str) -> dict:
    ridge = {k[len(prefix):]: z[k] for k in z.files if k.startswith(prefix)}
    ridge["coef"] = ridge.pop("coef_a") @ ridge.pop("coef_b")
    return ridge


def _compress_ridge(ridge: dict, rank: int) -> dict:
    U, S, Vt = torch.linalg.svd(torch.tensor(ridge["coef"], device="cuda" if torch.cuda.is_available() else "cpu"),
                                full_matrices=False)
    out = {k: v for k, v in ridge.items() if k != "coef"}
    out["coef_a"] = (U[:, :rank] * S[:rank]).cpu().numpy()
    out["coef_b"] = Vt[:rank].cpu().numpy()
    return out


def save(art: dict, folder: str, rank: int = RIDGE_RANK) -> None:
    """Weights only (no optimiser state): linear.npz, one .pt per net and ensemble.json."""
    os.makedirs(folder, exist_ok=True)
    ridge = _compress_ridge(art["ridge"]["ridge"], rank)
    flat = {f"ridge_{k}": v for k, v in ridge.items()}
    if art.get("ridge_uv") is not None:
        flat.update({f"winduv_{k}": v for k, v in _compress_ridge(art["ridge_uv"], WIND_RANK).items()})
    flat.update({f"local_{k}": v for k, v in art["local"].items()})
    flat.update(ols00=art["ridge"]["ols00"], yclim=art["yclim"])
    if art["ridge"].get("res00") is not None:
        flat.update({f"res00_{k}": v for k, v in art["ridge"]["res00"].items()})
    flat.update({f"static_{k}": v for k, v in art["static"].items()})
    as32 = lambda k, v: np.asarray(v) if k.startswith("static_") else np.asarray(v, np.float32)
    np.savez_compressed(os.path.join(folder, "linear.npz"), **{k: as32(k, v) for k, v in flat.items()})
    meta = []
    for net in art["nets"]:
        fname = f"net_{net['name']}_s{net['seed']}.pt"
        torch.save({"state": {k: v.half() if v.is_floating_point() else v for k, v in net["state"].items()},
                    "stats": net["stats"]}, os.path.join(folder, fname))
        meta.append({"file": fname, "name": net["name"], "base": net["base"], "seed": net["seed"],
                     "config": {k: list(v) if isinstance(v, tuple) else v for k, v in net["config"].items()}})
    json.dump({"ridge_weight": list(RIDGE_WEIGHT), "ridge_rank": rank, "wind_rank": WIND_RANK, "nets": meta,
               "net_defaults": NET_DEFAULTS, "pipeline_defaults": {k: (list(v) if isinstance(v, tuple) else v)
                                                                 for k, v in asdict(pipeline.Config()).items()}},
              open(os.path.join(folder, "ensemble.json"), "w"), indent=1)
    _save_offset(art, folder)


def load(folder: str) -> dict:
    z = np.load(os.path.join(folder, "linear.npz"))
    res00 = {k[6:]: z[k] for k in z.files if k.startswith("res00_")} or None
    art = {"ridge": {"ridge": _expand_ridge(z, "ridge_"), "ols00": z["ols00"], "res00": res00},
           "ridge_uv": _expand_ridge(z, "winduv_") if "winduv_coef_a" in z.files else None,
           "local": {k[6:]: z[k] for k in z.files if k.startswith("local_")}, "yclim": z["yclim"],
           "static": {k[7:]: z[k] for k in z.files if k.startswith("static_")}, "nets": []}
    meta = json.load(open(os.path.join(folder, "ensemble.json")))
    for m in meta["nets"]:
        blob = torch.load(os.path.join(folder, m["file"]), map_location="cpu", weights_only=False)
        cfg = {k: tuple(v) if isinstance(v, list) else v for k, v in m["config"].items()}
        art["nets"].append({"name": m["name"], "base": m["base"], "config": cfg, "seed": m["seed"],
                            "state": {k: v.float() if v.is_floating_point() else v for k, v in blob["state"].items()},
                            "stats": blob["stats"]})
    art["offset"] = _load_offset(folder)
    return art
