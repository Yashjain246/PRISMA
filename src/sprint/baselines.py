"""Baselines (Phase 6) on 300 fixed test targets (config = the configuration that generated them).

* 6.1 nearest-neighbour lookup in the training set (same config), re-measured with exact TMM;
* 6.2 differential evolution on the exact NumPy loss (popsize 15, maxiter 60, fixed seed, no polish),
  population evaluated vectorised, targets in parallel;
* 6.3 multi-start gradient: 8 random starts x 200 Adam steps through the TF TMM, best by exact loss.

Wall time per target = total wall time / 300 with the same 10-process parallelism for every method.
Run: ``python -m sprint.baselines [--methods nn,de,ms] [--n 300]``.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import differential_evolution

from .configs import mono_table
from .data import bounds, load_dataset, load_splits, targets
from .metrics_np import measure_batch
from .sampler import design_arrays
from .settings import TABLES
from .success import errors, success, summarize, target_loss


def test_targets(data, sp, n=300, seed=2026):
    idx = np.sort(np.random.default_rng(seed).choice(sp["test"], n, replace=False))
    return idx


def nn_lookup(data, sp, t):
    """6.1: nearest training design (same config) in normalised (S, log FWHM, R_min, n_h, dn)."""
    tr = sp["train"]
    feats = lambda S, F, R, nh, nd: np.stack([S, np.log(F), R, nh, nd - nh], 1)
    Ftr = feats(data["S"][tr], data["fwhm"][tr], data["R_min"][tr], data["n_h"][tr], data["n_d"][tr])
    sd = Ftr.std(0)
    Ft = feats(t["S"], t["fwhm"], t["R_min"], t["n_h"], t["n_d"])
    pick = np.empty(len(t["S"]), int)
    for i in range(len(pick)):
        same = np.nonzero(data["cfg"][tr] == t["cfg"][i])[0]
        dist = (((Ftr[same] - Ft[i]) / sd) ** 2).sum(1)
        pick[i] = tr[same[np.argmin(dist)]]
    return data["d_buffer"][pick], data["d_metal"][pick], data["d_bsa"][pick]


def _de_one(cfg, tS, tF, tR, nh, nd, seed):
    b = bounds()
    is2d = mono_table()[cfg] > 0
    bnds = [tuple(b[0]), tuple(b[1])] + ([] if is2d else [tuple(b[2])])
    t = dict(S=np.array([tS]), fwhm=np.array([tF]), R_min=np.array([tR]))

    def f(X):  # vectorised: X (dim, S)
        X = np.atleast_2d(X)
        n = X.shape[1]
        nl, d = design_arrays(np.full(n, cfg), X[0], X[1], X[2] if not is2d else np.full(n, 6.0))
        m = measure_batch(nl, d, nh, nd)
        tt = {k: np.repeat(v, n) for k, v in t.items()}
        return target_loss(m, tt)

    t0 = time.time()
    r = differential_evolution(f, bnds, popsize=15, maxiter=60, seed=seed, polish=False, vectorized=True,
                               updating="deferred", tol=0)
    x = r.x
    return (x[0], x[1], x[2] if not is2d else 6.0), time.time() - t0, r.nfev


def de(t, n_jobs=10, seed=0):
    res = Parallel(n_jobs=n_jobs)(
        delayed(_de_one)(int(t["cfg"][i]), t["S"][i], t["fwhm"][i], t["R_min"][i], t["n_h"][i], t["n_d"][i],
                         seed) for i in range(len(t["S"])))
    d = np.array([r[0] for r in res])
    return d[:, 0], d[:, 1], d[:, 2], np.array([r[1] for r in res]), np.array([r[2] for r in res])


def measure_t(t, db, dm, dbsa):
    nl, d = design_arrays(t["cfg"], db, dm, dbsa)
    return measure_batch(nl, d, t["n_h"], t["n_d"])


def per_target_frame(method, t, m, extra=None):
    e = errors(m, t)
    df = pd.DataFrame(dict(method=method, cfg=t["cfg"], S_t=t["S"], fwhm_t=t["fwhm"], R_min_t=t["R_min"],
                           S=m["S"], fwhm=m["fwhm"], R_min=m["R_min"], valid=m["valid"],
                           rel_dS=e["S"], rel_dFWHM=e["fwhm"], abs_dRmin=e["R_min"], success=success(m, t)))
    for k, v in (extra or {}).items():
        df[k] = v
    return df


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="nn,de,ms")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--ms-chunks", type=int, default=4)
    a = ap.parse_args(argv)
    data, sp = load_dataset(), load_splits()
    idx = test_targets(data, sp, a.n)
    t = targets(data, idx)
    TABLES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(row=idx, **t)).to_csv(TABLES / "test_targets.csv", index=False)
    summ_path = TABLES / "baselines.csv"
    summ = pd.read_csv(summ_path).to_dict("records") if summ_path.exists() else []
    summ = [s for s in summ if s["method"] not in a.methods.split(",")]
    frames = []
    if "nn" in a.methods:
        t0 = time.time()
        db, dm, dbsa = nn_lookup(data, sp, t)
        m = measure_t(t, db, dm, dbsa)
        summ.append(dict(summarize(m, t, time.time() - t0, "nn"), parallel="1 process"))
        frames.append(per_target_frame("nn", t, m))
        print(summ[-1], flush=True)
    if "de" in a.methods:
        t0 = time.time()
        db, dm, dbsa, secs, nfev = de(t, a.jobs)
        wall = time.time() - t0
        m = measure_t(t, db, dm, dbsa)
        s = summarize(m, t, wall, "de")
        s.update(parallel=f"{a.jobs} processes", single_process_sec_per_target=float(secs.mean()),
                 mean_nfev=float(nfev.mean()))
        summ.append(s)
        frames.append(per_target_frame("de", t, m, dict(seconds=secs)))
        print(summ[-1], flush=True)
    if "ms" in a.methods:
        from .refine import multistart

        t0 = time.time()
        # chunks of targets keep the full-batch TF tensors small (laptop RAM)
        parts = []
        for c in np.array_split(np.arange(len(t["S"])), a.ms_chunks):
            parts.append(multistart({k: v[c] for k, v in t.items()}, starts=8, steps=200, n_jobs=a.jobs,
                                    verbose=True)["metrics"])
            print(f"  chunk done ({len(c)} targets, {time.time() - t0:.0f}s)", flush=True)
        m = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
        summ.append(dict(summarize(m, t, time.time() - t0, "multistart"), parallel=f"TF + {a.jobs} processes"))
        frames.append(per_target_frame("multistart", t, m))
        print(summ[-1], flush=True)
    pd.DataFrame(summ).to_csv(summ_path, index=False)
    for f in frames:
        f.to_csv(TABLES / f"baseline_{f.method.iloc[0]}_targets.csv", index=False)


if __name__ == "__main__":
    main()
