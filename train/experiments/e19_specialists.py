"""E19: specialist nets, judged as channel replacements inside the recency-ridge blend (jun1, jun2).

All recipe nets share one loss over RH, T, U, V (sum_v RMSE_v / den_v). Here a net is trained with the
loss of only some variables (Config.den = 1e9 for the others, so their term and gradient vanish: the
only use of cfg.den is the denominator of that sum), and only the channels it specialises in replace the
channels of a recipe member inside the blend; the other channels keep the original member.
Run: python -m train.experiments.e19_specialists <variant> [...]   (log to cache/e19.log)
Variants (name -> trained channels):
- A:   local5, wind only (U, V), seeds 0, 1; replaces U,V of local_s0.
- B:   local5, thermo only (RH, T), seeds 0, 1; replaces RH,T of local_s0.
- C:   A and B together (no training: A's U,V and B's RH,T).
- Awf: local5wf (wind_feats), wind only, seed 1; replaces U,V of local_wf_s1.
- A9:  local9 (lags L9), wind only, seed 0; replaces U,V of t3_l9_base_s0.
Baseline = recipe blend with recency ridges (as e18). Reference rows: the plain seed-1 member instead of
seed 0 (seed noise), alone and averaged with seed 0.
Predictions are cached in cache/preds/t8_<variant>_s<seed>_<fold>.npy.
"""
import os
import sys
import time

import numpy as np
import torch

from downscaling import data, ensemble, linear, pipeline

from .e15_levers import FOLDS, PRED, RW, fmt, load_fold
from .e18_drift_nets import recency_ridge

BIG = 1e9
L5, L9 = ensemble.L5, ensemble.L9
WIND, THERMO = (2, 3), (0, 1)
# name -> (Config overrides, channels the loss counts, seeds, (replaced cache prefix, its seed per net seed))
VARIANTS = {
    "A": (dict(lags=L5), WIND, (0, 1), "local_s{}"),
    "B": (dict(lags=L5), THERMO, (0, 1), "local_s{}"),
    "Awf": (dict(lags=L5, wind_feats=True), WIND, (1,), "local_wf_s{}"),
    "A9": (dict(lags=L9), WIND, (0,), "t3_l9_base_s{}"),
}


def path(name, seed, fold):
    return os.path.join(PRED, f"t8_{name}_s{seed}_{fold}.npy")


def den_for(channels):
    den = list(pipeline.DEN.tolist())
    return tuple(den[v] if v in channels else BIG for v in range(4))


def train_variant(d, name):
    over, channels, seeds, _ = VARIANTS[name]
    Y, t, static = d["Ytr"], d["ttr"], d["static"]
    cfg = ensemble.member_config(dict(**over, den=den_for(channels)))
    inp = pipeline.build_inputs(d["Xtr"], t, cfg)
    for fold, fit, val in data.folds(t):
        if fold not in FOLDS:
            continue
        todo = [s for s in seeds if not os.path.exists(path(name, s, fold))]
        if not todo:
            continue
        inp_fit, inp_val = pipeline.subset(inp, fit), pipeline.subset(inp, val)
        xf, xv = pipeline.xi_of(inp_fit, static), pipeline.xi_of(inp_val, static)
        m = linear.fit_local_base(xf, Y[fit], t[fit])
        bf, bv = linear.predict_local_base(m, xf, t[fit]), linear.predict_local_base(m, xv, t[val])
        for seed in todo:
            t0 = time.time()
            cfg.seed = seed
            net = pipeline.fit_stage2(inp_fit, Y[fit], bf, static, cfg)
            np.save(path(name, seed, fold), pipeline.predict_stage2(net, inp_val, bv, static, cfg))
            print(f"{name} s{seed} {fold} done [{time.time() - t0:.0f}s] peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)


def blend_with(s, rr, member_delta):
    """Recency-ridge blend whose nets gain member_delta / 8 (hour 00 from the unweighted ridge)."""
    h = data.hour(s["t"])
    nets = s["nets"] + member_delta / 8
    nets[h == 0] = s["ridge"][h == 0]
    return np.where((h == 0)[:, None, None, None], s["ridge"], RW * rr + (1 - RW) * nets)


def ready(names, seeds):
    return all(os.path.exists(path(n, s, f)) for n in names for s in seeds for f in FOLDS)


def report(d, names):
    S = {f: load_fold(d, f) for f in FOLDS}
    rr = recency_ridge(d, S)
    base = {f: blend_with(s, rr[f], 0.0) for f, s in S.items()}
    ld = lambda n, f: np.load(os.path.join(PRED, f"{n}_{f}.npy"), mmap_mode="r")
    for f, s in S.items():
        print(f"{f}: recency-ridge baseline {data.score(base[f], s['y'], s['t'], s['clim'])[0]:.4f}")

    def show(label, delta_of):
        res = []
        for f, s in S.items():
            new = blend_with(s, rr[f], delta_of(f))
            r = data.paired_bootstrap(new, base[f], s["y"], s["t"], s["clim"])
            res.append(f"{f} {fmt(r)}")
        print(f"  {label:44s}", " | ".join(res), flush=True)

    def chan(spec, f):
        """Member change: list of (channels, new cache name, old cache name)."""
        out = np.zeros(S[f]["blend"].shape, np.float32)
        for chs, new, old in spec:
            out[..., list(chs)] += np.asarray(ld(new, f))[..., list(chs)] - np.asarray(ld(old, f))[..., list(chs)]
        return out

    print("replacement inside the recency-ridge blend, paired bootstrap vs baseline (scored hours):")
    show("noise: plain local_s1 for local_s0", lambda f: np.asarray(ld("local_s1", f)) - np.asarray(ld("local_s0", f)))
    show("noise: mean(local_s0, local_s1) for local_s0", lambda f: (np.asarray(ld("local_s1", f)) - np.asarray(ld("local_s0", f))) / 2)
    mk = lambda v, ch, s: (ch, f"t8_{v}_s{s}", VARIANTS[v][3].format(0))
    for v, ch in (("A", WIND), ("B", THERMO)):
        if ready([v], (0, 1)):
            show(f"{v} seed 0 {ch} for local_s0", lambda f: chan([mk(v, ch, 0)], f))
            show(f"{v} seed 1 {ch} for local_s0", lambda f: chan([mk(v, ch, 1)], f))
            show(f"{v} mean(seeds 0,1) {ch} for local_s0", lambda f: (chan([mk(v, ch, 0)], f) + chan([mk(v, ch, 1)], f)) / 2)
    if ready(["A", "B"], (0, 1)):
        for s in (0, 1):
            show(f"C seed {s} (A U,V + B RH,T) for local_s0", lambda f: chan([mk("A", WIND, s), mk("B", THERMO, s)], f))
        show("C mean(seeds 0,1) for local_s0", lambda f: sum(chan([mk("A", WIND, s), mk("B", THERMO, s)], f) for s in (0, 1)) / 2)
    if ready(["Awf"], (1,)):
        show("noise: plain local_wf_s0 for local_wf_s1", lambda f: np.asarray(ld("local_wf_s0", f)) - np.asarray(ld("local_wf_s1", f)))
        show("Awf s1 U,V for local_wf_s1", lambda f: chan([(WIND, "t8_Awf_s1", "local_wf_s1")], f))
    if ready(["A9"], (0,)):
        show("noise: plain t3_l9_base_s1 for _s0", lambda f: np.asarray(ld("t3_l9_base_s1", f)) - np.asarray(ld("t3_l9_base_s0", f)))
        show("A9 s0 U,V for t3_l9_base_s0", lambda f: chan([(WIND, "t8_A9_s0", "t3_l9_base_s0")], f))


if __name__ == "__main__":
    d = data.load()
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.36)
    names = [a for a in sys.argv[1:] if a in VARIANTS]
    for name in names:
        train_variant(d, name)
    report(d, names)
