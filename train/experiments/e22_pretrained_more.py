"""E22: more pretrained-encoder members on top of the v6 12-net set, and a greedy forward selection.

Run (from the repo root):
  python -m train.experiments.e22_pretrained_more train <name>[@seeds] ...   train members (fold predictions cached, skipped if present)
  python -m train.experiments.e22_pretrained_more queue [deadline_epoch]     the whole queue, no new training after the deadline
  python -m train.experiments.e22_pretrained_more table                      per-member alone / error corr / gain over the 12-net baseline
  python -m train.experiments.e22_pretrained_more greedy                     greedy forward selection over every cached member
Baseline = the 8 scratch nets + cnx s0, s1 + cnxwf s0 + reg s0, plain mean of 12, blended with the recency ridge as in e20.
A member counts only if its paired day-block bootstrap gain is positive on BOTH folds (jun1, jun2).
"""
import os
import sys
import time

import numpy as np
import torch

from downscaling import data, ensemble

from . import e20_pretrained as e20
from .e15_levers import FOLDS, PRED, fmt, load_fold
from .e18_drift_nets import recency_ridge

L5 = ensemble.L5
RW = e20.RW
BASE12 = ["pt_cnx_s0", "pt_cnx_s1", "pt_cnxwf_s0", "pt_reg_s0"]
L9_SEEDS = [f"t3_l9_base_s{k}" for k in (0, 1, 2)]       # three of the 8 scratch nets (the other 5 are inside S['nets'])

# name -> (cache template, backbone kwargs, Config overrides); same layout as e20.VARIANTS
NEW = {
    "reg32": dict(arch="regnety_032"),
    "regx32": dict(arch="regnetx_032"),
    "reg8": dict(arch="regnety_008"),
    "cnxp": dict(arch="convnext_pico"),
    "cnxt": dict(arch="convnext_tiny"),
    "r26d": dict(arch="resnet26d"),
    "rnst": dict(arch="resnest26d"),
    "eff0": dict(arch="efficientnet_b0"),
    "dn121": dict(arch="densenet121"),
    "mbv3": dict(arch="mobilenetv3_large_100"),
    "dla34": dict(arch="dla34"),
    "r2n50": dict(arch="res2net50_26w_4s"),
}
for k, bb in NEW.items():
    e20.VARIANTS[k] = (f"pt_{k}_s{{s}}_{{f}}", bb, {})
e20.VARIANTS["reg5"] = ("pt_reg5_s{s}_{f}", dict(arch="regnety_016"), dict(lags=L5))
e20.VARIANTS["regday"] = ("pt_regday_s{s}_{f}", dict(arch="regnety_016"), dict(day_ctx=True))
e20.VARIANTS["regwf"] = ("pt_regwf_s{s}_{f}", dict(arch="regnety_016"), dict(wind_feats=True))
e20.VARIANTS["reg224"] = ("pt_reg224_s{s}_{f}", dict(arch="regnety_016", size=(224, 128)), {})

# metric-aligned loss mix (Config.rmse_loss = 0.7): scratch local9 and reg
e20.VARIANTS["rl7"] = ("rl7_l9_s{s}_{f}", None, dict(rmse_loss=0.7))
e20.VARIANTS["regrl7"] = ("pt_regrl7_s{s}_{f}", dict(arch="regnety_016"), dict(rmse_loss=0.7))
e20.VARIANTS["reg192"] = ("pt_reg192_s{s}_{f}", dict(arch="regnety_016", size=(192, 128)), {})   # 224x128 ran out of GPU memory

# (name, seeds) in priority order
QUEUE = [("reg", (1, 2)), ("rl7", (0,)), ("regrl7", (0,)), ("reg32", (0,)), ("cnxp", (0,)), ("regx32", (0,)), ("reg8", (0,)), ("cnxt", (0,)),
         ("r26d", (0,)), ("eff0", (0,)), ("rnst", (0,)), ("dn121", (0,)), ("mbv3", (0,)), ("dla34", (0,)), ("r2n50", (0,)),
         ("reg5", (0,)), ("regday", (0,)), ("regwf", (0,)), ("reg224", (0,)), ("reg192", (0,))]


def weights_ready(name):
    bb = e20.VARIANTS[name][1]
    return bb is None or os.path.exists(os.path.expanduser(f"~/.cache/e20_weights/{bb['arch']}.safetensors"))


def train(d, name, seeds, log=print):
    t0 = time.time()
    try:
        e20.train_variant(d, name, seeds)
    except Exception as e:                      # one architecture failing (no features_only, OOM) must not stop the queue
        log(f"{name}: FAILED {type(e).__name__}: {str(e)[:200]}")
        torch.cuda.empty_cache()
        return
    log(f"{name} seeds {seeds}: wall {time.time() - t0:.0f}s")


def have(name, seed):
    return all(os.path.exists(e20.path(name, seed, f)) for f in FOLDS)


def run_queue(d, deadline):
    pending = list(QUEUE)
    while pending:
        progressed = False
        for item in list(pending):
            name, seeds = item
            if time.time() > deadline:
                print("deadline reached, no new training", flush=True)
                return
            if all(have(name, s) for s in seeds):
                pending.remove(item)
                continue
            if not weights_ready(name):
                continue
            pending.remove(item)
            progressed = True
            train(d, name, seeds, log=lambda m: print(m, flush=True))
        if not progressed:
            break
    print("queue finished; not run:", pending, flush=True)


# ---------------------------------------------------------------- analysis
class Ctx:
    def __init__(self, d):
        self.S = {f: load_fold(d, f) for f in FOLDS}
        self.rr = recency_ridge(d, self.S)
        self.orig = {f: self.blend(f, self.S[f]["nets"]) for f in FOLDS}

    def ld(self, n, f):
        return np.asarray(np.load(os.path.join(PRED, f"{n}_{f}.npy"), mmap_mode="r"), dtype=np.float32)

    def blend(self, f, nets):
        return e20.blend_ridge_w(self.S[f], self.rr[f], nets, RW)

    def nets(self, f, add=(), drop=()):
        """Plain mean of the 8 scratch nets (minus `drop`) and the members `add`."""
        tot = 8 * np.asarray(self.S[f]["nets"], dtype=np.float32)
        for m in drop:
            tot = tot - self.ld(m, f)
        for m in add:
            tot = tot + self.ld(m, f)
        return tot / (8 - len(drop) + len(add))

    def gain(self, f, new, old):
        s = self.S[f]
        return data.paired_bootstrap(new, old, s["y"], s["t"], s["clim"])

    def score(self, f, p):
        s = self.S[f]
        return data.score(p, s["y"], s["t"], s["clim"])[0]


def member_names():
    out = set()
    for fn in os.listdir(PRED):
        if fn.startswith("pt_") and fn.endswith("_jun1.npy"):
            n = fn[:-9]
            if os.path.exists(os.path.join(PRED, n + "_jun2.npy")):
                out.add(n)
    return sorted(out)


def table(d):
    c = Ctx(d)
    base = {f: c.blend(f, c.nets(f, BASE12)) for f in FOLDS}
    print("12-net baseline vs original 8:", " | ".join(f"{f} {fmt(c.gain(f, base[f], c.orig[f]))}" for f in FOLDS))
    print("baseline scores:", " ".join(f"{f} {c.score(f, base[f]):.4f}" for f in FOLDS))
    for n in member_names():
        if n in BASE12:
            continue
        alone = " ".join(f"{f} {c.score(f, c.ld(n, f)):.4f}" for f in FOLDS)
        corr = " ".join(f"{f} {e20.err_corr(c.ld(n, f), c.nets(f, BASE12), c.S[f]['y'], c.S[f]['t']):.3f}" for f in FOLDS)
        add = {f: c.blend(f, c.nets(f, BASE12 + [n])) for f in FOLDS}
        print(f"{n}: alone {alone} | corr {corr}\n   + to 12: " + " | ".join(f"{f} {fmt(c.gain(f, add[f], base[f]))}" for f in FOLDS), flush=True)


def greedy(d):
    c = Ctx(d)
    pool = [n for n in member_names() if n not in BASE12]
    drops = [m for m in L9_SEEDS[1:]]          # local9 s1, s2 may be removed (they are inside the 8 nets)
    add, drop = list(BASE12), []
    cur = {f: c.blend(f, c.nets(f, add, drop)) for f in FOLDS}
    b12 = {f: c.blend(f, c.nets(f, BASE12)) for f in FOLDS}
    print("start: 12-net baseline", " ".join(f"{f} {c.score(f, cur[f]):.4f}" for f in FOLDS), flush=True)
    while True:
        best = None
        for kind, n in [("+", n) for n in pool if n not in add] + [("-", m) for m in drops if m not in drop]:
            a, dr = (add + [n], drop) if kind == "+" else (add, drop + [n])
            new = {f: c.blend(f, c.nets(f, a, dr)) for f in FOLDS}
            g = {f: c.gain(f, new[f], cur[f]) for f in FOLDS}
            if all(g[f]["delta"] > 0 for f in FOLDS):
                m = np.mean([g[f]["delta"] for f in FOLDS])
                print(f"   cand {kind}{n}: " + " | ".join(f"{f} {fmt(g[f])}" for f in FOLDS), flush=True)
                if best is None or m > best[0]:
                    best = (m, kind, n, new, g)
        if best is None:
            break
        _, kind, n, new, g = best
        (add if kind == "+" else drop).append(n)
        cur = new
        print(f"STEP {kind}{n}: " + " | ".join(f"{f} {fmt(g[f])}" for f in FOLDS), flush=True)
    print("final add:", add[len(BASE12):], "drop:", drop)
    print("final vs 12-net baseline:", " | ".join(f"{f} {fmt(c.gain(f, cur[f], b12[f]))}" for f in FOLDS))
    print("final vs original 8-net:", " | ".join(f"{f} {fmt(c.gain(f, cur[f], c.orig[f]))}" for f in FOLDS))
    print("final scores:", " ".join(f"{f} {c.score(f, cur[f]):.4f}" for f in FOLDS))


def evaluate(d, add, drop=()):
    """A fixed set (the 12-net baseline + `add` - `drop`) against the 12-net baseline and the original 8 nets."""
    c = Ctx(d)
    b12 = {f: c.blend(f, c.nets(f, BASE12)) for f in FOLDS}
    new = {f: c.blend(f, c.nets(f, BASE12 + list(add), list(drop))) for f in FOLDS}
    print(f"set +{list(add)} -{list(drop)}: scores", " ".join(f"{f} {c.score(f, new[f]):.4f}" for f in FOLDS))
    print("  vs 12-net:", " | ".join(f"{f} {fmt(c.gain(f, new[f], b12[f]))}" for f in FOLDS))
    print("  vs 8-net: ", " | ".join(f"{f} {fmt(c.gain(f, new[f], c.orig[f]))}" for f in FOLDS), flush=True)


def rl7(d):
    """Metric-aligned loss mix: each variant against its MSE-loss twin (alone per variable, error corr, REPLACING / ADDED)."""
    c = Ctx(d)
    base = {f: c.blend(f, c.nets(f, BASE12)) for f in FOLDS}
    for new, twin in (("rl7_l9_s0", "t3_l9_base_s0"), ("pt_regrl7_s0", "pt_reg_s0")):
        if not all(os.path.exists(os.path.join(PRED, f"{new}_{f}.npy")) for f in FOLDS):
            print(new, "missing")
            continue
        print(f"== {new} vs twin {twin}")
        for f in FOLDS:
            s = c.S[f]
            a, b = c.ld(new, f), c.ld(twin, f)
            per = lambda p: data.score(p, s["y"], s["t"], s["clim"])
            sa, sb = per(a), per(b)
            pv = lambda r: " ".join(f"{1 - r[1][v] / r[2][v]:.4f}" for v in range(4))
            print(f"  {f}: alone {sa[0]:.4f} vs twin {sb[0]:.4f} (delta {sa[0] - sb[0]:+.4f}); per variable RH,T,U,V new {pv(sa)} | twin {pv(sb)}; error corr with twin {e20.err_corr(a, b, s['y'], s['t']):.3f}")
        in12 = twin in BASE12 or twin == "pt_reg_s0"
        rep_add, rep_drop = ([twin], []) if in12 else ([], [twin])
        rep = {f: c.blend(f, c.nets(f, [m for m in BASE12 if m != twin] + [new], [] if in12 else [twin])) for f in FOLDS}
        add = {f: c.blend(f, c.nets(f, BASE12 + [new])) for f in FOLDS}
        print("  REPLACING twin (in the 12-net set):", " | ".join(f"{f} {fmt(c.gain(f, rep[f], base[f]))}" for f in FOLDS))
        print("  ADDED to the 12-net baseline:      ", " | ".join(f"{f} {fmt(c.gain(f, add[f], base[f]))}" for f in FOLDS), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    d = data.load()
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.85)
    if cmd == "train":
        for arg in sys.argv[2:]:
            name, _, sd = arg.partition("@")
            train(d, name, tuple(int(k) for k in sd.split(",")) if sd else (0,), log=lambda m: print(m, flush=True))
    elif cmd == "queue":
        run_queue(d, float(sys.argv[2]) if len(sys.argv) > 2 else time.time() + 3600)
    elif cmd == "table":
        table(d)
    elif cmd == "eval":                       # eval <add,add,...> [drop,drop,...]
        evaluate(d, sys.argv[2].split(","), sys.argv[3].split(",") if len(sys.argv) > 3 else ())
    elif cmd == "rl7":
        rl7(d)
    elif cmd == "greedy":
        greedy(d)
