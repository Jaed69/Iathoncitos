"""E20: ImageNet-pretrained-encoder U-Net as a blend member (A), and loss weight on the scored hours (B).

Baseline = recipe blend with recency ridges (as e18/e19, no per-hour offsets); folds jun1, jun2.
Run: python -m train.experiments.e20_pretrained <name> [...]   (log: cache/e20.log via shell redirect)
A (local9 inputs, same loss/folds/epochs as the recipe members, seed 0; cache pt_<name>_s<seed>_<fold>.npy):
- r34:  resnet34 backbone, full fine-tune, encoder lr x0.25
- cnx:  convnext_nano backbone, full fine-tune, encoder lr x0.25
- r34f: resnet34, stem + layer1 frozen, encoder lr x0.25 (not run: r34 was already negative)
- cnx1: convnext_nano, full fine-tune, encoder at the full lr
Append @0,1 to a name to run several seeds, e.g. cnx@0,1 (the report adds every seed as one extra member).
B (local9 seed 0 with Config.scored_weight = k on hours % 3 == 0; cache sw_k<k>_s0_<fold>.npy): sw2, sw4.
A member is judged (1) alone, (2) ADDED to the 8 recipe nets, (3) REPLACING t3_l9_base_s0, all through
data.paired_bootstrap against the baseline blend, plus the error correlation with the current net mean.
"""
import gc
import os
import sys
import time

import numpy as np
import torch

from downscaling import data, ensemble, linear, pipeline, pretrained

from .e15_levers import FOLDS, PRED, RW, fmt, load_fold
from .e18_drift_nets import recency_ridge
from .e19_specialists import blend_with

L9 = ensemble.L9
REF = "t3_l9_base_s0"          # the recipe's local9 seed 0
# name -> (cache path template, backbone kwargs or None, Config overrides)
VARIANTS = {
    "r34": ("pt_r34_s{s}_{f}", dict(arch="resnet34"), {}),
    "cnx": ("pt_cnx_s{s}_{f}", dict(arch="convnext_nano"), {}),
    "r34f": ("pt_r34f_s{s}_{f}", dict(arch="resnet34", freeze_stages=2), {}),
    "cnx1": ("pt_cnx1_s{s}_{f}", dict(arch="convnext_nano", enc_lr_mult=1.0), {}),    # encoder at the full learning rate
    # step 2 (diversity hunt, judged on top of 8 nets + cnx s0, s1)
    "cnx01": ("pt_cnx01_s{s}_{f}", dict(arch="convnext_nano", enc_lr_mult=0.1), {}),
    "cnxc": ("pt_cnxc_s{s}_{f}", dict(arch="convnext_nano", base="clim"), dict(use_base=False)),          # clim base, like clim9
    "cnxwf": ("pt_cnxwf_s{s}_{f}", dict(arch="convnext_nano"), dict(wind_feats=True)),
    "eff": ("pt_eff_s{s}_{f}", dict(arch="efficientnetv2_rw_t"), {}),
    "reg": ("pt_reg_s{s}_{f}", dict(arch="regnety_016"), {}),
    "sw1": ("sw_k1_s{s}_{f}", None, dict(scored_weight=1.0)),      # control: must reproduce t3_l9_base_s0 up to seed noise
    "sw2": ("sw_k2_s{s}_{f}", None, dict(scored_weight=2.0)),
    "sw4": ("sw_k4_s{s}_{f}", None, dict(scored_weight=4.0)),
}


def path(name, seed, fold):
    return os.path.join(PRED, VARIANTS[name][0].format(s=seed, f=fold) + ".npy")


def train_variant(d, name, seeds=(0,)):
    _, bb, over = VARIANTS[name]
    Y, t, static = d["Ytr"], d["ttr"], d["static"]
    cfg = ensemble.member_config({**dict(lags=L9), **over})      # an override may replace the lags
    inp = pipeline.build_inputs(d["Xtr"], t, cfg)
    for fold, fit, val in data.folds(t):
        if fold not in FOLDS:
            continue
        todo = [s for s in seeds if not os.path.exists(path(name, s, fold))]
        if not todo:
            continue
        inp_fit, inp_val = pipeline.subset(inp, fit), pipeline.subset(inp, val)
        xf, xv = pipeline.xi_of(inp_fit, static), pipeline.xi_of(inp_val, static)
        if bb is not None and bb.get("base") == "clim":
            yc = data.climatology(Y[fit], t[fit])
            bf, bv = yc[data.hour(t[fit])], yc[data.hour(t[val])]
        else:
            m = linear.fit_local_base(xf, Y[fit], t[fit])
            bf, bv = linear.predict_local_base(m, xf, t[fit]), linear.predict_local_base(m, xv, t[val])
        for seed in todo:
            t0 = time.time()
            cfg.seed = seed
            torch.cuda.reset_peak_memory_stats()
            if bb is None:
                net = pipeline.fit_stage2(inp_fit, Y[fit], bf, static, cfg)
                pred = pipeline.predict_stage2(net, inp_val, bv, static, cfg)
            else:
                with pretrained.use(bb["arch"], bb.get("freeze_stages", 0), bb.get("enc_lr_mult", 0.25), size=bb.get("size")):
                    net = pipeline.fit_stage2(inp_fit, Y[fit], bf, static, cfg, log=lambda s: print(s, flush=True))
                    pred = pipeline.predict_stage2(net, inp_val, bv, static, cfg)
            np.save(path(name, seed, fold), pred)
            print(f"{name} s{seed} {fold} done [{time.time() - t0:.0f}s] peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)
            del net
            gc.collect()
            torch.cuda.empty_cache()


def err_corr(a, b, y, t):
    """Mean over variables of the Pearson correlation of the two error fields on the scored hours."""
    k = data.hour(t) % data.SCORED_EVERY == 0
    ea, eb = (np.asarray(a)[k] - y[k]), (np.asarray(b)[k] - y[k])
    return float(np.mean([np.corrcoef(ea[..., v].ravel(), eb[..., v].ravel())[0, 1] for v in range(4)]))


def blend_ridge_w(s, rr, nets, rw):
    """Blend of the recency ridge and `nets` with per-variable ridge weight rw (hour 00 = unweighted ridge)."""
    h = data.hour(s["t"])
    nets = np.array(nets)
    nets[h == 0] = s["ridge"][h == 0]
    return np.where((h == 0)[:, None, None, None], s["ridge"], rw * rr + (1 - rw) * nets)


def hunt(d, names, base_names=("cnx",), seeds=(0, 1), orig=True):
    """Diversity hunt: each name's seed 0 ADDED on top of 8 nets + the base members (and the base set against the original blend)."""
    S = {f: load_fold(d, f) for f in FOLDS}
    rr = recency_ridge(d, S)
    ld = lambda n, f: np.asarray(np.load(os.path.join(PRED, f"{n}_{f}.npy"), mmap_mode="r"))
    ex = {f: [ld(f"pt_{b}_s{k}" if b != "cnx" else "pt_cnx_s%d" % k, f) for b in base_names for k in seeds] for f in FOLDS}
    n_ex = len(base_names) * len(seeds)
    orig_b = {f: blend_ridge_w(S[f], rr[f], S[f]["nets"], RW) for f in FOLDS}
    with_ex = lambda f, w=1.0, extra=(): (8 * S[f]["nets"] + w * sum(ex[f]) + sum(extra)) / (8 + w * n_ex + len(extra))
    base = {f: blend_ridge_w(S[f], rr[f], with_ex(f), RW) for f in FOLDS}
    gain = lambda new, old: " | ".join(f"{f} {fmt(data.paired_bootstrap(new[f], old[f], S[f]['y'], S[f]['t'], S[f]['clim']))}" for f in FOLDS)
    for f in FOLDS:
        print(f"{f}: orig blend {data.score(orig_b[f], S[f]['y'], S[f]['t'], S[f]['clim'])[0]:.4f}; with {n_ex} cnx {data.score(base[f], S[f]['y'], S[f]['t'], S[f]['clim'])[0]:.4f}")
    print("8 nets + cnx s0,s1 vs original 8 nets:", gain(base, orig_b))
    cur = lambda f: with_ex(f)
    for name in names:
        if not all(os.path.exists(path(name, 0, f)) for f in FOLDS):
            print(f"{name}: missing")
            continue
        new = {f: np.load(path(name, 0, f)) for f in FOLDS}
        corr = " ".join(f"{f} {err_corr(new[f], cur(f), S[f]['y'], S[f]['t']):.3f}" for f in FOLDS)
        alone = " ".join(f"{f} {data.score(new[f], S[f]['y'], S[f]['t'], S[f]['clim'])[0]:.4f}" for f in FOLDS)
        added = {f: blend_ridge_w(S[f], rr[f], with_ex(f, extra=[new[f]]), RW) for f in FOLDS}
        print(f"{name}: alone {alone} | error corr with current net mean {corr}\n   ADDED on top of cnx x2: {gain(added, base)}\n   vs orig 8: {gain(added, orig_b)}", flush=True)


def sets(d):
    """Candidate final net sets (plain mean of the 8 recipe nets and the listed members), against the original 8 nets."""
    S = {f: load_fold(d, f) for f in FOLDS}
    rr = recency_ridge(d, S)
    ld = lambda n, f: np.asarray(np.load(os.path.join(PRED, f"{n}_{f}.npy"), mmap_mode="r"))
    orig_b = {f: blend_ridge_w(S[f], rr[f], S[f]["nets"], RW) for f in FOLDS}
    cnx2 = ["pt_cnx_s0", "pt_cnx_s1"]
    cands = {"cnx x2": cnx2, "cnx x2 + reg": cnx2 + ["pt_reg_s0"], "cnx x2 + cnxwf": cnx2 + ["pt_cnxwf_s0"],
             "cnx x2 + reg + cnxwf": cnx2 + ["pt_reg_s0", "pt_cnxwf_s0"],
             "cnx x2 + reg + cnxwf + cnxc": cnx2 + ["pt_reg_s0", "pt_cnxwf_s0", "pt_cnxc_s0"],
             "cnx x2 + reg + cnxwf + cnxc + eff": cnx2 + ["pt_reg_s0", "pt_cnxwf_s0", "pt_cnxc_s0", "pt_eff_s0"]}
    for label, mem in cands.items():
        res, alone = [], []
        for f in FOLDS:
            nets = (8 * S[f]["nets"] + sum(ld(m, f) for m in mem)) / (8 + len(mem))
            new = blend_ridge_w(S[f], rr[f], nets, RW)
            r = data.paired_bootstrap(new, orig_b[f], S[f]["y"], S[f]["t"], S[f]["clim"])
            res.append(f"{f} {data.score(new, S[f]['y'], S[f]['t'], S[f]['clim'])[0]:.4f} {fmt(r)}")
        print(f"  {label:36s}", " | ".join(res), flush=True)


def weights(d):
    """(d) up-weight of the cnx pair in the net average, and per-variable ridge weight optimum."""
    S = {f: load_fold(d, f) for f in FOLDS}
    rr = recency_ridge(d, S)
    ld = lambda n, f: np.asarray(np.load(os.path.join(PRED, f"{n}_{f}.npy"), mmap_mode="r"))
    ex = {f: ld("pt_cnx_s0", f) + ld("pt_cnx_s1", f) for f in FOLDS}
    orig_b = {f: blend_ridge_w(S[f], rr[f], S[f]["nets"], RW) for f in FOLDS}
    nets_w = lambda f, w: (8 * S[f]["nets"] + w * ex[f]) / (8 + 2 * w)
    base = {f: blend_ridge_w(S[f], rr[f], nets_w(f, 1.0), RW) for f in FOLDS}
    print("(d) up-weight w of each cnx seed in the net average (w=1: plain mean of 10); vs w=1 and vs original 8 nets:")
    for w in (1.0, 1.5, 2.0, 3.0):
        new = {f: blend_ridge_w(S[f], rr[f], nets_w(f, w), RW) for f in FOLDS}
        a = " | ".join(f"{f} {fmt(data.paired_bootstrap(new[f], base[f], S[f]['y'], S[f]['t'], S[f]['clim']))}" for f in FOLDS)
        b = " | ".join(f"{f} {fmt(data.paired_bootstrap(new[f], orig_b[f], S[f]['y'], S[f]['t'], S[f]['clim']))}" for f in FOLDS)
        print(f"  w={w}: vs w=1: {a}\n         vs orig 8: {b}", flush=True)
    print("per-variable ridge weight optimum (score of the variable alone = 1 - RMSE/den, scored hours), current RIDGE_WEIGHT", tuple(RW))
    grid = np.arange(0.0, 1.01, 0.05, dtype=np.float32)
    for label, nets_of in (("8 nets", lambda f: S[f]["nets"]), ("8 nets + cnx x2", lambda f: nets_w(f, 1.0))):
        for f in FOLDS:
            s = S[f]
            sc = np.stack([data.score(blend_ridge_w(s, rr[f], nets_of(f), np.full(4, g, np.float32)), s["y"], s["t"], s["clim"])[1:] for g in grid])   # (G, 2, 4): num, den
            per_v = 1 - sc[:, 0] / sc[:, 1]
            print(f"  {label:16s} {f}: best ridge weight per variable (RH,T,U,V) {tuple(np.round(grid[per_v.argmax(0)], 2))}")
            for v, nm in enumerate(("RH", "T", "U", "V")):
                print(f"      {nm}: at current {per_v[int(round(RW[v] * 20)), v]:.4f}, at best {per_v[:, v].max():.4f}")


def report(d, names, seeds=(0,)):
    S = {f: load_fold(d, f) for f in FOLDS}
    rr = recency_ridge(d, S)
    base = {f: blend_with(s, rr[f], 0.0) for f, s in S.items()}
    ld = lambda n, f: np.asarray(np.load(os.path.join(PRED, f"{n}_{f}.npy"), mmap_mode="r"))
    for f, s in S.items():
        print(f"{f}: recency-ridge baseline {data.score(base[f], s['y'], s['t'], s['clim'])[0]:.4f}; "
              f"{REF} alone {data.score(ld(REF, f), s['y'], s['t'], s['clim'])[0]:.4f}; "
              f"net mean alone {data.score(s['nets'], s['y'], s['t'], s['clim'])[0]:.4f}; "
              f"corr({REF}, net mean) {err_corr(ld(REF, f), s['nets'], s['y'], s['t']):.3f}")

    def blend_gain(delta):
        return " | ".join(f"{f} {fmt(data.paired_bootstrap(blend_with(s, rr[f], delta(f)), base[f], s['y'], s['t'], s['clim']))}" for f, s in S.items())

    for name in names:
        have = [k for k in seeds if all(os.path.exists(path(name, k, f)) for f in FOLDS)]
        if not have:
            print(f"{name}: predictions missing, skipped")
            continue
        new = {k: {f: np.load(path(name, k, f)) for f in FOLDS} for k in have}
        for k in have:
            print(f"== {name} (seed {k})")
            for f, s in S.items():
                alone = data.score(new[k][f], s["y"], s["t"], s["clim"])[0]
                vs_ref = data.paired_bootstrap(new[k][f], ld(REF, f), s["y"], s["t"], s["clim"])
                print(f"  {f}: alone {alone:.4f} | vs {REF} alone {fmt(vs_ref)} | error corr with net mean {err_corr(new[k][f], s['nets'], s['y'], s['t']):.3f}")
            print(f"  blend {'ADDED to the 8 nets':28s}", blend_gain(lambda f: 8 * (new[k][f] - S[f]["nets"]) / 9))      # nets = (8 nets + new) / 9
            print(f"  blend {'REPLACING ' + REF:28s}", blend_gain(lambda f: new[k][f] - ld(REF, f)), flush=True)    # hour 00 -> ridge in blend_with
        if len(have) > 1:
            n = len(have)
            print(f"== {name} seeds {have}: each ADDED as its own member ({n} extra)")
            print(f"  blend {'ADDED':28s}", blend_gain(lambda f: 8 * (sum(new[k][f] for k in have) - n * S[f]["nets"]) / (8 + n)), flush=True)


if __name__ == "__main__":
    d = data.load()
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.85)
    if sys.argv[1] == "hunt":
        hunt(d, sys.argv[2:])
        sys.exit()
    if sys.argv[1] == "sets":
        sets(d)
        sys.exit()
    if sys.argv[1] == "weights":
        weights(d)
        sys.exit()
    for arg in sys.argv[1:]:
        name, _, sd = arg.partition("@")
        seeds = tuple(int(k) for k in sd.split(",")) if sd else (0,)
        if name in VARIANTS:
            train_variant(d, name, seeds)
            report(d, [name], seeds)
