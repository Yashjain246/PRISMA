"""Evaluation of a trained inverse network (Phases 7.5, 7.6, 8.1).

For a run directory (``runs/<name>``) and a split (``val`` for model selection, ``test`` once at the end):

* NN-only: one forward pass per target, exact NumPy metrics of the proposed design;
* NN + refine: targets that are not yet a success are refined with K Adam steps through the TF TMM
  (``sprint.refine.refine``), in chunks to bound memory;
* tables: summary, per-configuration breakdown, failure reasons; a figure with error histograms.

On the test split it also scores the 300 fixed baseline targets (``results/tables/test_targets.csv``),
with wall time per target, for the comparison with the Phase-6 baselines.

Run: ``python -m sprint.evaluate --run runs/nn_base --split val [--refine-steps 100] [--jobs 10]``.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import yaml

from .configs import all_configs
from .data import Normalizer, features, load_dataset, load_splits, targets
from .metrics_np import reason_text
from .model import build_model, unit_to_thickness
from .physics_loss import LossConfig, windows_for
from .refine import refine
from .settings import DATA, FIGURES, TABLES
from .success import TOL, errors, success, summarize


def load_run(run: Path):
    """Model (best weights) + its config + the dataset normaliser."""
    cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    m = cfg["model"]
    model = build_model(m["width"], m["depth"], m.get("layernorm", False), m.get("residual", False),
                        m.get("heads", 1), cfg["seed"])
    model.load_weights(str(run / "final.weights.h5"))  # train.py restores the best Stage-B weights
    return model, cfg, Normalizer.load(DATA / "dataset_norm.json")


def nn_propose(model, cfg, X, t, n_jobs):
    """Unit thicknesses (best head by exact loss when multi-head) and their exact metrics."""
    from .train import predict_unit

    heads = cfg["model"].get("heads", 1)
    U = predict_unit(model, X, "all" if heads > 1 else "first")
    if heads == 1:
        d = unit_to_thickness(U, t["cfg"]).numpy()
        return U, windows_for(d, t, n_jobs).exact
    from .success import target_loss

    best_U, best_m, best_key = None, None, None
    for h in range(heads):
        d = unit_to_thickness(U[:, h], t["cfg"]).numpy()
        ex = windows_for(d, t, n_jobs).exact
        key = np.where(success(ex, t), -1e9, 0.0) + target_loss(ex, t)
        if best_U is None:
            best_U, best_m, best_key = U[:, h].copy(), ex, key
        else:
            b = key < best_key
            best_U[b] = U[b, h]
            for k in best_m:
                best_m[k] = np.where(b, ex[k], best_m[k])
            best_key = np.minimum(key, best_key)
    return best_U, best_m


def nn_and_refine(model, cfg, X, t, steps, n_jobs, chunk=600):
    """NN-only and NN+refine exact metrics + timings for targets ``t``."""
    t0 = time.time()
    U, m_nn = nn_propose(model, cfg, X, t, n_jobs)
    t_nn = time.time() - t0
    m_ref = {k: np.array(v, copy=True) for k, v in m_nn.items()}
    ok = success(m_nn, t)
    todo = np.nonzero(~ok)[0]
    lc = LossConfig(**cfg["loss"])
    lc.use_penalties = True  # refinement always uses the feasibility penalties (as in the design tool)
    steps_used = np.zeros(len(ok), int)
    t1 = time.time()
    for c in range(0, len(todo), chunk):
        idx = todo[c : c + chunk]
        r = refine(U[idx], {k: v[idx] for k, v in t.items()}, steps, 0.05, lc, n_jobs, early_stop=True)
        # keep the refined design only where it is better (a success, or a lower exact loss)
        from .success import target_loss

        key_new = np.where(r["success"], -1e9, 0.0) + r["loss"]
        sub_old = {k: v[idx] for k, v in m_nn.items()}
        key_old = target_loss(sub_old, {k: v[idx] for k, v in t.items()})
        take = key_new < key_old
        for k in m_ref:
            m_ref[k][idx[take]] = np.asarray(r["metrics"][k])[take]
        steps_used[idx] = r["steps"]
        print(f"  refined {min(c + chunk, len(todo))}/{len(todo)} ({time.time() - t1:.0f}s)", flush=True)
    t_ref = time.time() - t1
    return m_nn, m_ref, t_nn, t_ref, steps_used


def per_config(m, t, name):
    s = success(m, t)
    cfgs = all_configs()
    df = pd.DataFrame(dict(cfg=t["cfg"], success=s, valid=m["valid"]))
    g = df.groupby("cfg").agg(n=("success", "size"), success=("success", "mean"), valid=("valid", "mean"))
    g["name"] = [cfgs[i].name for i in g.index]
    g["buffer"] = [cfgs[i].buffer for i in g.index]
    g["metal"] = [cfgs[i].metal for i in g.index]
    g["top"] = [cfgs[i].top for i in g.index]
    g["method"] = name
    return g.reset_index()


def failure_reasons(m, t):
    """Which success criterion fails how often (several can fail at once)."""
    e = errors(m, t)
    s = success(m, t)
    f = ~s
    with np.errstate(invalid="ignore"):
        rows = dict(
            invalid_dip=(~m["valid"]) & f,
            dS_gt_3pct=m["valid"] & ~(e["S"] <= TOL["S"]) & f,
            dFWHM_gt_10pct=m["valid"] & ~(e["fwhm"] <= TOL["fwhm"]) & f,
            dRmin_gt_0p05=m["valid"] & ~(e["R_min"] <= TOL["R_min"]) & f,
        )
    out = {k: int(v.sum()) for k, v in rows.items()}
    codes = pd.Series([reason_text(int(c)) for c in m["reason"][~m["valid"]]]).value_counts()
    return out, codes.to_dict()


def histograms(m_nn, m_ref, t, path):
    import matplotlib.pyplot as plt

    from .plotting import SERIES, save, setup

    setup()
    e1, e2 = errors(m_nn, t), errors(m_ref, t)
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    spec = [("S", "|ΔS| / S (%)", 100, TOL["S"] * 100), ("fwhm", "|ΔFWHM| / FWHM (%)", 100, TOL["fwhm"] * 100),
            ("R_min", "|ΔR_min|", 1, TOL["R_min"])]
    for a, (k, lab, sc, tol) in zip(ax, spec):
        v1 = np.nan_to_num(e1[k] * sc, nan=np.inf)
        v2 = np.nan_to_num(e2[k] * sc, nan=np.inf)
        hi = max(np.percentile(v1[np.isfinite(v1)], 99), tol * 2)
        bins = np.linspace(0, hi, 50)
        a.hist(np.clip(v1, 0, hi), bins, color=SERIES[0], alpha=0.75, label="NN only")
        a.hist(np.clip(v2, 0, hi), bins, color=SERIES[1], alpha=0.75, label="NN + refine")
        a.axvline(tol, color="#333333", lw=1, ls="--")
        a.set_xlabel(lab)
        a.set_ylabel("targets")
    ax[0].legend(frameon=False)
    fig.tight_layout()
    save(fig, path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--refine-steps", type=int, default=100)
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--tag", default=None, help="suffix for output files (default: run name)")
    ap.add_argument("--no-baselines", action="store_true", help="test split: do not rescore the 300 baseline targets")
    a = ap.parse_args(argv)
    run = Path(a.run)
    tag = a.tag or run.name
    model, cfg, norm = load_run(run)
    data, sp = load_dataset(), load_splits()
    idx = sp[a.split]
    X, t = features(data, idx, norm, cfg.get("drop_theta_c", False)), targets(data, idx)
    print(f"{a.split}: {len(idx)} targets", flush=True)
    m_nn, m_ref, t_nn, t_ref, steps = nn_and_refine(model, cfg, X, t, a.refine_steps, a.jobs)
    s_nn = summarize(m_nn, t, t_nn, "nn_only")
    s_ref = summarize(m_ref, t, t_nn + t_ref, f"nn_refine_K{a.refine_steps}")
    s_ref["mean_refine_steps_failures"] = float(steps[~success(m_nn, t)].mean()) if (~success(m_nn, t)).any() else 0.0
    for s in (s_nn, s_ref):
        s.update(split=a.split, run=tag, jobs=a.jobs)
    out = dict(summary=[s_nn, s_ref])
    out["fail_nn"], out["invalid_reasons_nn"] = failure_reasons(m_nn, t)
    out["fail_ref"], out["invalid_reasons_ref"] = failure_reasons(m_ref, t)
    print(json.dumps(out, indent=1, default=float), flush=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    pre = f"nn_{a.split}_{tag}"
    pd.DataFrame(out["summary"]).to_csv(TABLES / f"{pre}.csv", index=False)
    pd.concat([per_config(m_nn, t, "nn_only"), per_config(m_ref, t, "nn_refine")]).to_csv(
        TABLES / f"{pre}_by_config.csv", index=False)
    (TABLES / f"{pre}_failures.json").write_text(json.dumps(
        {k: v for k, v in out.items() if k != "summary"}, indent=1), encoding="utf-8")
    e1, e2 = errors(m_nn, t), errors(m_ref, t)
    pd.DataFrame(dict(row=idx, cfg=t["cfg"], success_nn=success(m_nn, t), success_ref=success(m_ref, t),
                      rel_dS_nn=e1["S"], rel_dFWHM_nn=e1["fwhm"], abs_dRmin_nn=e1["R_min"],
                      rel_dS_ref=e2["S"], rel_dFWHM_ref=e2["fwhm"], abs_dRmin_ref=e2["R_min"],
                      refine_steps=steps)).to_csv(TABLES / f"{pre}_rows.csv", index=False)
    histograms(m_nn, m_ref, t, FIGURES / f"{pre}_errors.png")

    if a.split == "test" and not a.no_baselines:  # the 300 baseline targets, timed, for 8.1's speed/success comparison
        tt = pd.read_csv(TABLES / "test_targets.csv")
        rows = tt["row"].to_numpy()
        Xb, tb = features(data, rows, norm, cfg.get("drop_theta_c", False)), targets(data, rows)
        m_nn_b, m_ref_b, tn, tr, _ = nn_and_refine(model, cfg, Xb, tb, a.refine_steps, a.jobs)
        bl = pd.read_csv(TABLES / "baselines.csv")
        bl = bl[~bl["method"].str.startswith("nn_")]
        add = [dict(summarize(m_nn_b, tb, tn, "nn_only"), parallel=f"TF + {a.jobs} processes"),
               dict(summarize(m_ref_b, tb, tn + tr, f"nn_refine_K{a.refine_steps}"),
                    parallel=f"TF + {a.jobs} processes")]
        pd.concat([bl, pd.DataFrame(add)]).to_csv(TABLES / "baselines.csv", index=False)
        print(pd.DataFrame(add).to_string(), flush=True)


if __name__ == "__main__":
    main()
