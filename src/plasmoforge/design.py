"""PlasmoForge design tool.

Target mode:
    python -m plasmoforge.design --S 58 --fwhm 0.02 --nh 1.381 --nd 1.395 [--rmin 0.05]
                            [--metals Ag,Au] [--buffers MgF2] [--top BSA,WS2] [--preset adrenal_pc12]
Rules mode:
    python -m plasmoforge.design --preset blood_jurkat --rule "S>=55" --rule "Rmin<=0.1" --objective min_fwhm

Pipeline: filter allowed configs -> NN proposal for every config -> exact grading -> refine the best 20
-> rank by normalised target error (tie-break FoM) -> top 5 with distinct material combinations ->
±5 % thickness robustness -> JSON + markdown + R(θ) plots + achievable-region plot in
results/designs/<timestamp>/. Every reported number is an exact (NumPy TMM) metric.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
import yaml

from .configs import all_configs, filter_configs, mono_table
from .data import CONT, Normalizer, bounds, continuous_inputs
from .materials import load_samples
from . import metrics_np
from .metrics_np import measure_batch, measure_parallel, reason_text
from .model import build_model, unit_to_thickness, thickness_to_unit
from .physics_loss import LossConfig, physics_loss, windows_for
from .refine import refine
from .sampler import design_arrays
from .settings import DATA, RESULTS, ROOT
from .success import TOL, errors, success, target_loss
from .tmm_np import reflectance, stack

MODEL_DIR = RESULTS / "model"


# --------------------------------------------------------------------------- model
def load_model(model_dir: Path = MODEL_DIR):
    cfg = yaml.safe_load((model_dir / "config.yaml").read_text(encoding="utf-8"))
    m = cfg["model"]
    model = build_model(m["width"], m["depth"], m.get("layernorm", False), m.get("residual", False),
                        m.get("heads", 1), cfg["seed"])
    model.load_weights(str(model_dir / "model.weights.h5"))
    model.drop_theta_c = bool(cfg.get("drop_theta_c", False))  # input ablated away in the final model
    norm = Normalizer.load(model_dir / "norm.json")
    return model, norm, m.get("heads", 1)


def nn_propose(model, norm, heads, cfg_ids, S, fwhm, rmin, nh, nd) -> np.ndarray:
    """Unit thicknesses (n_cfg, H, 3) proposed by the NN for one target and every config."""
    from .configs import onehot_matrix
    from .tmm_np import critical_angle_deg

    n = len(cfg_ids)
    th_c = float(critical_angle_deg(nh, 1.51508))
    cont = continuous_inputs(np.full(n, S), np.full(n, fwhm), np.full(n, rmin), np.full(n, nh),
                             np.full(n, nd), np.full(n, th_c))
    z = norm(cont)
    if getattr(model, "drop_theta_c", False):
        z[:, CONT.index("theta_c")] = 0.0
    X = np.concatenate([z, onehot_matrix()[cfg_ids]], 1).astype(np.float32)
    U = model(X, training=False).numpy().astype(np.float64)
    return U if U.ndim == 3 else U[:, None, :]


def exact(cfg, U, nh, nd, n_jobs=1):
    b = bounds()
    d = b[:, 0] + U * (b[:, 1] - b[:, 0])
    nl, dd = design_arrays(cfg, d[:, 0], d[:, 1], d[:, 2])
    m = measure_parallel(nl, dd, nh, nd, n_jobs)
    return m, dd


# --------------------------------------------------------------------------- scoring
def norm_error(m, t):
    """Normalised target error: each error divided by its success tolerance, combined in quadrature;
    invalid designs get +100."""
    e = errors(m, t)
    z = np.sqrt((np.nan_to_num(e["S"], nan=10) / TOL["S"]) ** 2 + (np.nan_to_num(e["fwhm"], nan=10) / TOL["fwhm"]) ** 2
                + (np.nan_to_num(e["R_min"], nan=1) / TOL["R_min"]) ** 2)
    return np.where(m["valid"], z, 100 + z)


def limiting(m_row, t_row) -> str:
    """Which constraint limits an unsuccessful design (largest error / tolerance)."""
    if not m_row["valid"]:
        return "no valid dip: " + reason_text(int(m_row["reason"]))
    e = {k: abs(m_row[k] - t_row[k]) / (abs(t_row[k]) if k != "R_min" else 1.0) for k in ("S", "fwhm", "R_min")}
    r = {k: e[k] / TOL[k] for k in e}
    k = max(r, key=r.get)
    name = {"S": "sensitivity", "fwhm": "FWHM", "R_min": "R_min"}[k]
    return f"{name} (error {e[k]:.3g} vs tolerance {TOL[k]})"


# --------------------------------------------------------------------------- rules mode
RULE_RE = re.compile(r"^\s*(S|FWHM|Rmin|FoM|theta)\s*(>=|<=)\s*([0-9.eE+-]+)\s*$")
KEYMAP = {"S": "S", "FWHM": "fwhm", "Rmin": "R_min", "FoM": "FoM", "theta": "theta_res"}


def parse_rules(rules):
    out = []
    for r in rules:
        mm = RULE_RE.match(r)
        if not mm:
            raise SystemExit(f"cannot parse rule {r!r}; use e.g. S>=55, FWHM<=0.05, Rmin<=0.1")
        out.append((KEYMAP[mm.group(1)], mm.group(2), float(mm.group(3))))
    return out


def rules_violation(m, rules):
    """Sum of relative rule violations (0 when all rules hold); invalid dips add 1000."""
    viol = np.zeros(len(m["valid"]))
    for k, op, v in rules:
        x = np.nan_to_num(np.asarray(m[k], float), nan=1e3)
        viol += np.maximum(0, (v - x) if op == ">=" else (x - v)) / max(abs(v), 1e-3)
    return viol + 1e3 * (~np.asarray(m["valid"], bool))


def rules_ok(m, rules):
    ok = m["valid"].copy()
    for k, op, v in rules:
        with np.errstate(invalid="ignore"):
            ok &= (m[k] >= v) if op == ">=" else (m[k] <= v)
    return ok


def objective_value(m, objective):
    """Lower is better."""
    with np.errstate(invalid="ignore", divide="ignore"):
        if objective == "min_fwhm":
            return m["fwhm"]
        if objective == "max_fom":
            return -m["FoM"]
        if objective == "max_s":
            return -m["S"]
        if objective == "min_rmin":
            return m["R_min"]
    raise SystemExit(f"unknown objective {objective}")


def rules_refine(cfg, U0, nh, nd, rules, objective, steps=150, lr=0.05, n_jobs=10):
    """Adam on sigmoid thicknesses with loss = objective + 10·Σ hinge(rules) + feasibility penalties.
    Keeps the best exact design per row: rule-satisfying designs by objective, else by violation."""
    from .metrics_tf import prepare
    from .penalties import penalties
    from .refine import cfg_consts, compiled_grad

    def loss_of(m, aux):
        vals = dict(S=m["S"], fwhm=m["fwhm"], R_min=m["R_min"], theta_res=m["theta_res"], FoM=m["S"] / m["fwhm"])
        hinge = tf.zeros_like(m["S"])
        for i, (kk, op, _) in enumerate(rules):
            x, v = vals[kk], aux["bound"][i]  # bound values are inputs: one compile per rule structure
            hinge += tf.nn.relu((v - x) if op == ">=" else (x - v)) / tf.maximum(tf.abs(v), 1e-3)
        if objective == "min_fwhm":
            obj = tf.math.log(m["fwhm"])
        elif objective == "max_fom":
            obj = -tf.math.log(tf.abs(vals["FoM"]) + 1e-6)
        elif objective == "max_s":
            obj = -m["S"] / 50.0
        else:
            obj = m["R_min"]
        pen = tf.add_n(list(penalties(m).values()))
        return tf.where(m["found"] & m["ok"], obj + 10.0 * hinge, tf.zeros_like(obj)) + pen

    grad_fn = compiled_grad(("rules", tuple((kk, op) for kk, op, _ in rules), objective), loss_of)
    aux = {"bound": tf.constant([float(v) for _, _, v in rules], tf.float64)}

    B = len(cfg)
    t = dict(cfg=cfg, n_h=np.broadcast_to(np.asarray(nh, float), (B,)).copy(),
             n_d=np.broadcast_to(np.asarray(nd, float), (B,)).copy())
    z = tf.Variable(np.log(np.clip(U0, 1e-4, 1 - 1e-4) / (1 - np.clip(U0, 1e-4, 1 - 1e-4))))
    opt = tf.keras.optimizers.Adam(lr)
    best_u, best_key, best_m = U0.copy(), np.full(B, np.inf), None
    nl = design_arrays(cfg, 1000.0, 20.0, 5.0)[0]
    consts = cfg_consts(cfg)
    no_rows_done = tf.zeros(B, tf.bool)
    for k in range(steps + 1):
        u = tf.sigmoid(z)
        d_np = unit_to_thickness(u, cfg).numpy()
        win = windows_for(d_np, t, n_jobs)
        ex = win.exact
        feas = rules_ok(ex, rules)
        key = np.where(feas, objective_value(ex, objective), 1e6 + rules_violation(ex, rules))
        key = np.nan_to_num(key, nan=1e9)
        better = key < best_key
        best_u[better] = u.numpy()[better]
        best_key[better] = key[better]
        if best_m is None:
            best_m = {kk: np.array(v, dtype=float if np.asarray(v).dtype.kind == "f" else np.asarray(v).dtype)
                      for kk, v in ex.items()}
        for kk, v in ex.items():
            best_m[kk][better] = np.asarray(v)[better]
        if k == steps:
            break
        g = grad_fn(tf.convert_to_tensor(z), prepare(nl, t["n_h"], t["n_d"], win), *consts, no_rows_done, aux)
        opt.apply_gradients([(g, z)])
    return best_u, best_m, best_key


# --------------------------------------------------------------------------- robustness & plots
def robustness(cfg_id, d, nh, nd, t=None, rules=None, n=200, frac=0.05, seed=0, n_jobs=1):
    """±5 % uniform thickness perturbation (continuous layers; 2D layer thickness is discrete)."""
    return robustness_batch([cfg_id], [d], nh, nd, t, rules, n, frac, seed, n_jobs)[0]


def robustness_batch(cfg_ids, ds, nh, nd, t=None, rules=None, n=200, frac=0.05, seed=0, n_jobs=1):
    """:func:`robustness` for several designs in one exact-metrics batch (each design gets the same
    ``seed``-determined perturbations as a single call would)."""
    dd, cc = [], []
    for cfg_id, d in zip(cfg_ids, ds):
        rng = np.random.default_rng(seed)
        f = 1 + rng.uniform(-frac, frac, (n, 3))
        if mono_table()[cfg_id] > 0:
            f[:, 2] = 1.0
        dd.append(np.asarray(d, float)[None, :] * f)
        cc.append(np.full(n, cfg_id))
    if not dd:
        return []
    nl, _ = design_arrays(np.concatenate(cc), 1, 1, 1)
    m_all = measure_parallel(nl, np.concatenate(dd), nh, nd, n_jobs)
    out = []
    for i in range(len(dd)):
        m = {k: v[i * n:(i + 1) * n] for k, v in m_all.items()}
        if rules is not None:
            ok = rules_ok(m, rules)
        else:
            tt = {k: np.full(n, v) for k, v in t.items()}
            ok = success(m, tt)
        v = m["valid"]
        sd = lambda x: float(np.nanstd(x[v])) if v.any() else float("nan")
        out.append(dict(yield_=float(ok.mean()), valid_fraction=float(v.mean()), fwhm_std_deg=sd(m["fwhm"]),
                        theta_res_std_deg=sd(m["theta_res"]), S_std=sd(m["S"])))
    return out


def plot_curves(out, rank, cfg, d, nh, nd, m):
    from .plotting import plt, save, setup, SERIES

    setup()
    c = all_configs()[cfg]
    nl, _ = design_arrays(np.array([cfg]), 1, 1, 1)
    lo = min(m["theta_res"], m["theta_res_d"]) - max(4 * m["fwhm"], 0.3)
    hi = max(m["theta_res"], m["theta_res_d"]) + max(4 * m["fwhm"], 0.3)
    th = np.linspace(lo, hi, 4000)
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    for n_, lab, col in ((nh, "healthy", SERIES[0]), (nd, "diseased", SERIES[1])):
        ax.plot(th, reflectance(stack(1.51508, nl[0], n_), d, th), color=col, lw=1.6, label=f"{lab} n = {n_:.4f}")
    ax.set(xlabel="Angle of incidence (deg)", ylabel="Reflectance R_p",
           title=f"#{rank} {c.name}: S {m['S']:.1f} deg/RIU, FWHM {m['fwhm']:.4f} deg")
    ax.legend()
    save(fig, out / f"design_{rank}_R_theta.png")


def plot_region(out, nh, nd, evaluated, chosen, target):
    """Achievable FWHM vs S at this (n_h, n_d): dataset rows with n_h within ±0.01 plus the exact
    NN/refined designs evaluated for this query; lower envelope per metal; target marked."""
    from .plotting import METAL_COLOR, INK, plt, save, setup

    setup()
    fig, ax = plt.subplots(figsize=(6, 4))
    pts = []
    p = DATA / "dataset.npz"
    if p.exists():
        z = np.load(p)
        sel = np.abs(z["n_h"] - nh) <= 0.01
        cfgs = all_configs()
        for c, S, F in zip(z["cfg"][sel], z["S"][sel], z["fwhm"][sel]):
            pts.append((cfgs[c].metal, S, F))
    for metal, S, F in evaluated:
        pts.append((metal, S, F))
    for metal, col in METAL_COLOR.items():
        P = np.array([(S, F) for mm, S, F in pts if mm == metal and np.isfinite(S) and np.isfinite(F)])
        if not len(P):
            continue
        ax.scatter(P[:, 0], P[:, 1], s=4, color=col, alpha=0.25, lw=0)
        bins = np.linspace(P[:, 0].min(), P[:, 0].max(), 25)
        env = [(0.5 * (a + b), P[(P[:, 0] >= a) & (P[:, 0] < b), 1].min()) for a, b in zip(bins[:-1], bins[1:])
               if ((P[:, 0] >= a) & (P[:, 0] < b)).any()]
        if env:
            e = np.array(env)
            ax.plot(e[:, 0], e[:, 1], color=col, lw=2, label=f"{metal}: best FWHM")
    for S, F in chosen:
        ax.scatter([S], [F], s=40, facecolor="none", edgecolor=INK, lw=1.2)
    if target is not None:
        ax.scatter([target[0]], [target[1]], marker="*", s=160, color="#ec4647", edgecolor="white", lw=1.0,
                   label="target", zorder=5)
    ax.set_yscale("log")
    ax.set(xlabel="Sensitivity S (deg/RIU)", ylabel="FWHM (deg)",
           title=f"Achievable region, n_h = {nh:.4f}, n_d = {nd:.4f} (circles: returned designs)")
    ax.legend()
    save(fig, out / "achievable_region.png")


# --------------------------------------------------------------------------- input checks
N_PRISM = 1.51508
TRAIN_N = (1.33, 1.42)      # sample-index range of the training data (sampler.sample_indices)
TRAIN_DN = (0.002, 0.04)    # |n_d - n_h| range of the training data


def _canon(values, allowed, what):
    """Map user material names to the canonical spelling (case-insensitive); unknown names are an error."""
    if values is None:
        return None
    lut = {a.lower(): a for a in allowed}
    out, bad = [], []
    for v in values.split(","):
        v = v.strip()
        if v.lower() in lut:
            out.append(lut[v.lower()])
        else:
            bad.append(v)
    if bad:
        raise SystemExit(f"unknown {what} {', '.join(bad)}; choose from {', '.join(allowed)}")
    return ",".join(out)


def validate(args) -> list[str]:
    """Reject inputs that have no physical meaning; return warnings for inputs outside the training data.

    Errors (SystemExit with a clear message): unknown material, 2D layer count outside 1-5, sample index
    at or above the prism index (no total internal reflection, so no SPR dip), n_h = n_d (S undefined),
    non-positive S or FWHM targets, negative R_min target.
    """
    from .materials import load_materials

    mats = load_materials()
    by_role = lambda r: [m.name for m in mats.values() if m.role == r]
    args.metals = _canon(args.metals, by_role("metal"), "metal")
    args.buffers = _canon(args.buffers, by_role("buffer"), "buffer")
    args.top = _canon(args.top, by_role("top") + by_role("top2d"), "top layer")
    if args.layers is not None:
        try:
            L = [int(v) for v in args.layers.split(",")]
        except ValueError:
            raise SystemExit(f"--layers must be integers 1-5, e.g. 1,2 (got {args.layers!r})")
        if not all(1 <= v <= 5 for v in L):
            raise SystemExit(f"2D layer counts must be between 1 and 5 (got {args.layers})")
    for name, n in (("n_h", args.nh), ("n_d", args.nd)):
        if not (1.0 <= n < N_PRISM - 0.01):
            raise SystemExit(f"{name} = {n} is outside 1.0-{N_PRISM - 0.01:.3f}: the sample index must be below the "
                             f"BK7 prism index ({N_PRISM}) for total internal reflection and an SPR dip")
    if abs(args.nd - args.nh) < 1e-4:
        raise SystemExit(f"n_h and n_d must differ (|n_d - n_h| >= 1e-4); got {args.nh} and {args.nd}: "
                         "the sensitivity S = dtheta/dn is undefined otherwise")
    if args.S is not None and not args.S > 0:
        raise SystemExit(f"target S must be positive (deg/RIU; the shift direction is handled automatically), "
                         f"got {args.S}")
    if args.fwhm is not None and not args.fwhm > 0:
        raise SystemExit(f"target FWHM must be positive (deg), got {args.fwhm}")
    if not args.rmin >= 0:
        raise SystemExit(f"target R_min must be between 0 and 0.1, got {args.rmin}")
    warn = []
    if args.rmin > 0.1:
        warn.append(f"R_min target {args.rmin} lowered to 0.1 (design rule R_min <= 0.1)")
    lo, hi = TRAIN_N
    if not (lo <= args.nh <= hi and lo <= args.nd <= hi):
        warn.append(f"sample indices outside the training range {lo}-{hi}: the network extrapolates; the reported "
                    "numbers are still exact, but good designs may be missed (no buffer index matches samples "
                    "far outside 1.31-1.39)")
    dn = abs(args.nd - args.nh)
    if not (TRAIN_DN[0] <= dn <= TRAIN_DN[1]):
        warn.append(f"|n_d - n_h| = {dn:.4g} outside the training range {TRAIN_DN[0]}-{TRAIN_DN[1]}: the network "
                    "extrapolates; the reported numbers are still exact")
    for w in warn:
        print("WARNING:", w)
    return warn


# --------------------------------------------------------------------------- main
def run(args) -> dict:
    """Answer one design query (see the module docstring); returns the report dict."""
    previous = metrics_np.ENGINE
    metrics_np.set_engine(getattr(args, "engine", "xla"))
    try:
        return _run(args)
    finally:
        metrics_np.set_engine(previous)


def _run(args) -> dict:
    model, norm, heads = load_model(Path(args.model))
    if args.preset and args.preset not in load_samples():
        raise SystemExit(f"unknown preset {args.preset!r}; choose from {', '.join(load_samples())}")
    if args.preset:
        s = load_samples()[args.preset]
        args.nh = args.nh or s.n_healthy
        args.nd = args.nd or s.n_diseased
    if args.nh is None or args.nd is None:
        raise SystemExit("give --nh and --nd, or --preset")
    warnings = validate(args)
    rmin = min(args.rmin, 0.1)
    split = lambda x: None if x is None else [v.strip() for v in x.split(",")]
    cfgs = filter_configs(split(args.buffers), split(args.metals), split(args.top),
                          None if args.layers is None else [int(v) for v in split(args.layers)])
    if not cfgs:
        raise SystemExit("no configuration satisfies the material restrictions")
    ids = np.array([c.idx for c in cfgs])
    rules = parse_rules(args.rule) if args.rule else None
    combos = np.array([all_configs()[i].combo for i in ids])

    if rules is None:
        if args.S is None or args.fwhm is None:
            raise SystemExit("target mode needs --S and --fwhm (or use --rule ... --objective ...)")
        tgt = dict(S=args.S, fwhm=args.fwhm, R_min=rmin)
    else:
        tgt = None
    S_in = args.S if args.S is not None else 55.0
    F_in = args.fwhm if args.fwhm is not None else 0.05
    if rules is None:
        U = nn_propose(model, norm, heads, ids, S_in, F_in, rmin, args.nh, args.nd)
        if not np.isfinite(U).all():
            raise SystemExit("the network returned non-finite thicknesses for this input; please check the targets")
    else:
        # rules mode: query the network at several targets (an S rule sets S slightly above its bound;
        # FWHM from very narrow to wide) and let the exact rules/objective pick the best start per config
        s_rules = [v * (1.02 if op == ">=" else 0.98) for k, op, v in rules if k == "S"]
        S_q = s_rules[0] if s_rules else S_in
        F_q = [args.fwhm] if args.fwhm is not None else [0.005, 0.01, 0.02, 0.05, 0.1, 0.3]
        U = np.concatenate([nn_propose(model, norm, heads, ids, S_q, F, rmin, args.nh, args.nd) for F in F_q], 1)
    # exact grading of every proposal (all heads), keep the best head per config
    H = U.shape[1]
    C = len(ids)
    m_all, _ = exact(np.tile(ids, H), U.transpose(1, 0, 2).reshape(H * C, -1), args.nh, args.nd, args.jobs)
    allm = [{k: v[h * C:(h + 1) * C] for k, v in m_all.items()} for h in range(H)]  # one batch for all heads
    allU = [U[:, h] for h in range(H)]
    T = {k: np.full(len(ids), v) for k, v in (tgt or dict(S=S_in, fwhm=F_in, R_min=rmin)).items()}
    keyf = (lambda m: norm_error(m, T)) if rules is None else (
        lambda m: np.where(rules_ok(m, rules), objective_value(m, args.objective), 1e6 + rules_violation(m, rules)))
    keys = np.stack([np.nan_to_num(keyf(m), nan=1e9) for m in allm], 1)
    hb = np.argmin(keys, 1)
    U0 = np.stack([allU[h][i] for i, h in enumerate(hb)])
    m_best = {k: np.stack([np.asarray(m[k]) for m in allm], 1)[np.arange(len(ids)), hb] for k in allm[0]}
    evaluated = [(all_configs()[c].metal, allm[h]["S"][i], allm[h]["fwhm"][i]) for i, (c, h) in enumerate(zip(ids, hb))]

    # refine the best 20 (diverse first: best config per combination, then others)
    order = np.argsort(keys[np.arange(len(ids)), hb])
    picked, seen = [], set()
    for i in order:
        if combos[i] not in seen:
            picked.append(i)
            seen.add(combos[i])
        if len(picked) >= args.refine_top:
            break
    for i in order:
        if len(picked) >= args.refine_top:
            break
        if i not in picked:
            picked.append(i)
    picked = np.array(picked)
    tsub = dict(cfg=ids[picked], n_h=np.full(len(picked), args.nh), n_d=np.full(len(picked), args.nd))
    if rules is None:
        tsub.update({k: np.full(len(picked), v) for k, v in tgt.items()})
        r = refine(U0[picked], tsub, steps=args.steps, n_jobs=args.jobs)
        Uf, mf = r["u"], r["metrics"]
        # refine keeps best-by-exact-loss; also keep the unrefined proposal if it scores better
        m0 = {k: v[picked] for k, v in m_best.items()}  # the grading above already measured these
        T2 = {k: np.full(len(picked), v) for k, v in tgt.items()}
        use0 = norm_error(m0, T2) < norm_error(mf, T2)
        Uf[use0] = U0[picked][use0]
        for k in mf:
            mf[k] = np.where(use0, m0[k], mf[k])
        key = norm_error(mf, T2)
        tie = -np.nan_to_num(mf["FoM"], nan=0)
    else:
        Uf, mf, key = rules_refine(ids[picked], U0[picked], args.nh, args.nd, rules, args.objective,
                                   steps=args.steps, n_jobs=args.jobs)
        tie = np.zeros(len(picked))
    rank = np.lexsort((tie, np.round(key, 6)))
    results, used = [], set()
    out = Path(args.out) if args.out else RESULTS / "designs" / datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    b = bounds()
    chosen = []  # best design of each of the first 5 distinct material combinations
    for j in rank:
        cid = int(ids[picked][j])
        c = all_configs()[cid]
        if c.combo in used:
            continue
        used.add(c.combo)
        d = b[:, 0] + Uf[j] * (b[:, 1] - b[:, 0])
        dd = design_arrays(np.array([cid]), d[0], d[1], d[2])[1][0]
        # report the design exactly as printed: round the thicknesses (0.01 nm; top 0.001 nm), then
        # re-measure. Designs on a constraint boundary (R_min = 0.1) could otherwise fail it as written.
        chosen.append((cid, np.array([round(dd[0], 2), round(dd[1], 2), round(dd[2], 3)])))
        if len(chosen) >= 5:
            break
    cids = np.array([cid for cid, _ in chosen], int)
    dds = np.array([dd for _, dd in chosen], float).reshape(-1, 3)
    mr = measure_batch(design_arrays(cids, 1, 1, 1)[0], dds, args.nh, args.nd) if len(chosen) else {}
    tt = None if rules is not None else {k: v for k, v in tgt.items()}
    robs = robustness_batch(cids, dds, args.nh, args.nd, t=tt, rules=rules, n_jobs=args.jobs)
    for i, (cid, dd) in enumerate(chosen):
        c = all_configs()[cid]
        row = {k: (v[i].item() if hasattr(v[i], "item") else v[i]) for k, v in mr.items()}
        rob = robs[i]
        if rules is None:
            ok = bool(success({k: np.array([v]) for k, v in row.items()}, {k: np.array([v]) for k, v in tt.items()})[0])
            note = "meets all targets within tolerance" if ok else "closest achievable; limited by " + limiting(row, tt)
        else:
            ok = bool(rules_ok({k: np.array([v]) for k, v in row.items()}, rules)[0])
            note = "satisfies all rules" if ok else "violates rules (closest found)"
        if row["valid"] and row["R_min_d"] > 0.3:  # the R_min <= 0.1 rule applies to the healthy sample only
            note += f"; diseased-sample dip is shallow (R_min = {row['R_min_d']:.2f})"
        res = dict(rank=len(results) + 1, config=c.name, buffer=c.buffer, metal=c.metal, top=c.top,
                   top_layers_2d=c.layers if c.is_2d else None,
                   thickness_nm=dict(buffer=round(dd[0], 2), metal=round(dd[1], 2), top=round(dd[2], 3)),
                   achieved=dict(S_deg_per_RIU=row["S"], FWHM_deg=row["fwhm"], R_min=row["R_min"], FoM=row["FoM"],
                                 R_min_diseased=row["R_min_d"],
                                 DA=row["DA"], theta_res_deg=row["theta_res"], theta_res_diseased_deg=row["theta_res_d"],
                                 valid=bool(row["valid"])),
                   success=ok, feasibility_note=note, robustness_pm5pct=rob)
        if rules is None:
            res["asked"] = dict(S_deg_per_RIU=tgt["S"], FWHM_deg=tgt["fwhm"], R_min=tgt["R_min"])
        results.append(res)
        if row["valid"] and args.plots:
            plot_curves(out, res["rank"], cid, dd, args.nh, args.nd, row)
    if args.plots:
        plot_region(out, args.nh, args.nd, evaluated,
                    [(r["achieved"]["S_deg_per_RIU"], r["achieved"]["FWHM_deg"]) for r in results],
                    None if rules else (tgt["S"], tgt["fwhm"]))
    report = dict(query=dict(S=args.S, fwhm=args.fwhm, rmin=rmin, n_h=args.nh, n_d=args.nd, preset=args.preset,
                             metals=args.metals, buffers=args.buffers, top=args.top, rules=args.rule,
                             objective=args.objective if rules else None),
                  n_configs_considered=int(len(ids)), any_success=any(r["success"] for r in results),
                  warnings=warnings,
                  designs=results)
    (out / "designs.json").write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    (out / "summary.md").write_text(markdown(report), encoding="utf-8")
    print(markdown(report))
    print(f"\nOutputs in {out}")
    return report


def markdown(rep) -> str:
    q = rep["query"]
    lines = [f"# PlasmoForge designs", "",
             f"Query: n_h = {q['n_h']}, n_d = {q['n_d']}" + (f" (preset {q['preset']})" if q["preset"] else ""),
             (f"Targets: S = {q['S']} deg/RIU, FWHM = {q['fwhm']} deg, R_min = {q['rmin']}" if not q["rules"]
              else f"Rules: {', '.join(q['rules'])}; objective {q['objective']}"),
             f"Configurations considered: {rep['n_configs_considered']}. "
             + ("At least one design meets the request." if rep["any_success"]
                else "**No design meets the request; the closest designs are listed.**"), "",
             *[f"> Warning: {w}" for w in rep.get("warnings", [])], "",
             "| # | stack | buffer nm | metal nm | top nm | S (deg/RIU) | FWHM (deg) | R_min | R_min diseased | FoM (1/RIU) | ok | ±5 % yield | note |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rep["designs"]:
        a, t = r["achieved"], r["thickness_nm"]
        lines.append(f"| {r['rank']} | {r['config']} | {t['buffer']:.1f} | {t['metal']:.2f} | {t['top']:.3f} | "
                     f"{a['S_deg_per_RIU']:.2f} | {a['FWHM_deg']:.4f} | {a['R_min']:.3f} | {a.get('R_min_diseased', float('nan')):.3f} | {a['FoM']:.0f} | "
                     f"{'yes' if r['success'] else 'no'} | {r['robustness_pm5pct']['yield_']:.2f} | {r['feasibility_note']} |")
    return "\n".join(lines) + "\n"


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--S", type=float)
    ap.add_argument("--fwhm", type=float)
    ap.add_argument("--rmin", type=float, default=0.05)
    ap.add_argument("--nh", type=float)
    ap.add_argument("--nd", type=float)
    ap.add_argument("--preset")
    ap.add_argument("--metals")
    ap.add_argument("--buffers")
    ap.add_argument("--top")
    ap.add_argument("--layers", help="allowed 2D layer counts, e.g. 1,2")
    ap.add_argument("--rule", action="append")
    ap.add_argument("--objective", default="min_fwhm", choices=["min_fwhm", "max_fom", "max_s", "min_rmin"])
    ap.add_argument("--refine-top", dest="refine_top", type=int, default=20)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--jobs", type=int, default=min(10, os.cpu_count() or 1))
    ap.add_argument("--model", default=str(MODEL_DIR))
    ap.add_argument("--out")
    ap.add_argument("--no-plots", dest="plots", action="store_false",
                    help="skip the PNG figures (the web app draws its own)")
    ap.add_argument("--engine", default="xla", choices=["xla", "numpy"],
                    help="reflectance engine for the exact metrics (same physics; xla is faster)")
    return ap


def main(argv=None):
    return run(parser().parse_args(argv))


if __name__ == "__main__":
    main()
