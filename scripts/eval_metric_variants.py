"""Phases 4.1, 4.3, 4.4: window parity, metric-variant accuracy and gradient sanity.

Usage: python scripts/eval_metric_variants.py [--data data/dataset.npz] [--n 3000] [--ngrad 200]
Writes results/tables/metric_variants.csv, metric_gradients.csv and window_parity.txt.
"""
from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import pandas as pd
import tensorflow as tf

from sprint.metrics_np import measure_batch
from sprint.metrics_tf import evaluate_tf, find_windows
from sprint.sampler import design_arrays
from sprint.settings import ROOT, TABLES


def load(path, n, seed=0):
    z = np.load(path)
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(z["cfg"]), min(n, len(z["cfg"])), replace=False))
    return {k: z[k][idx] for k in z.files}


def tf_metrics(nl, d, nh, nd, win, variant, tau=0.02, kappa=0.02, bs=256):
    out = {k: [] for k in ("S", "fwhm", "R_min", "theta_res")}
    for s in range(0, len(d), bs):
        sl = slice(s, s + bs)
        from sprint.metrics_tf import Windows

        w = Windows(*[getattr(win, f)[sl] if isinstance(getattr(win, f), np.ndarray) else None
                      for f in ("lo_h", "hi_h", "lo_d", "hi_d", "theta2", "theta_c", "theta_c_d", "found")],
                    exact=None)
        m = evaluate_tf(nl[sl], tf.constant(d[sl]), nh[sl], nd[sl], w, variant, tau, kappa)
        for k in out:
            out[k].append(m[k].numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def accuracy(nl, d, z, win):
    rows = []
    variants = [("I", None, None)] + [("S", t, k) for t in (0.005, 0.01, 0.02, 0.05)
                                      for k in (0.005, 0.01, 0.02, 0.05)]
    for var, tau, kappa in variants:
        t0 = time.time()
        m = tf_metrics(nl, d, z["n_h"], z["n_d"], win, var, tau or 0.02, kappa or 0.02)
        eS = np.abs(m["S"] - z["S"]) / np.abs(z["S"])
        eF = np.abs(m["fwhm"] - z["fwhm"]) / z["fwhm"]
        eR = np.abs(m["R_min"] - z["R_min"])
        rows.append(dict(variant=var, tau=tau, kappa=kappa, n=len(d),
                         S_med=np.median(eS), S_p95=np.percentile(eS, 95),
                         F_med=np.median(eF), F_p95=np.percentile(eF, 95),
                         R_med=np.median(eR), R_max=eR.max(), R_p95=np.percentile(eR, 95),
                         seconds=time.time() - t0))
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df["passes"] = ((df.S_med <= 0.01) & (df.F_med <= 0.01) & (df.S_p95 <= 0.03) & (df.F_p95 <= 0.03)
                    & (df.R_max <= 0.01))
    return df


def gradients(nl, d, z, cfg2d, variant, tau=0.02, kappa=0.02, h=0.05):
    """Autodiff d(FWHM, theta_res, S)/d(thickness) vs central FD of exact metrics."""
    win = find_windows(nl, d, z["n_h"], z["n_d"], n_jobs=10)
    dv = tf.Variable(d)
    from sprint.metrics_tf import evaluate_tf as ev

    with tf.GradientTape(persistent=True) as tape:
        m = ev(nl, dv, z["n_h"], z["n_d"], win, variant, tau, kappa)
        f = {"fwhm": m["fwhm"], "theta_res": m["theta_res"], "S": m["S"]}
        sums = {k: tf.reduce_sum(v) for k, v in f.items()}
    ad = {k: tape.gradient(v, dv).numpy() for k, v in sums.items()}  # rows independent
    rows = []
    for k in range(3):
        e = np.zeros_like(d)
        e[:, k] = h
        mp = measure_batch(nl, d + e, z["n_h"], z["n_d"])
        mm = measure_batch(nl, d - e, z["n_h"], z["n_d"])
        for q in ("fwhm", "theta_res", "S"):
            fd = (mp[q] - mm[q]) / (2 * h)
            for i in range(len(d)):
                if k == 2 and cfg2d[i]:
                    continue  # 2D top thickness is fixed (L x monolayer)
                ok = mp["valid"][i] and mm["valid"][i]
                rows.append(dict(variant=variant, layer=k, metric=q, ad=ad[q][i, k], fd=fd[i], ok=ok))
    return pd.DataFrame(rows)


def grad_summary(g, thr):
    out = []
    for (var, q), t in g[g.ok].groupby(["variant", "metric"]):
        big = np.abs(t.fd) > thr[q]
        sign = np.mean(np.sign(t.ad[big]) == np.sign(t.fd[big]))
        rel = np.abs(t.ad[big] - t.fd[big]) / np.abs(t.fd[big])
        out.append(dict(variant=var, metric=q, n=int(big.sum()), n_small_excluded=int((~big).sum()),
                        sign_agreement=sign, median_rel_err=np.median(rel), p90_rel_err=np.percentile(rel, 90)))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "dataset.npz"))
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--ngrad", type=int, default=200)
    ap.add_argument("--skip-acc", action="store_true")
    a = ap.parse_args()
    TABLES.mkdir(parents=True, exist_ok=True)
    from sprint.configs import mono_table

    z = load(a.data, a.n)
    nl, d = design_arrays(z["cfg"], z["d_buffer"], z["d_metal"], z["d_bsa"])
    t0 = time.time()
    win = find_windows(nl, d, z["n_h"], z["n_d"], n_jobs=10)
    dt = time.time() - t0
    same = all(np.array_equal(getattr(win, a_), z[b]) for a_, b in
               [("lo_h", "fine_lo"), ("hi_h", "fine_hi"), ("lo_d", "fine_lo_d"), ("hi_d", "fine_hi_d")])
    msg = (f"4.1 window parity on {len(d)} dataset designs: identical={same}, all found={win.found.all()}, "
           f"all valid={win.exact['valid'].all()}, time {dt:.1f}s ({dt / len(d) * 1e3:.2f} ms/design, 10 jobs)")
    print(msg, flush=True)
    (TABLES / "window_parity.txt").write_text(msg + "\n")
    if not a.skip_acc:
        acc = accuracy(nl, d, z, win)
        acc.to_csv(TABLES / "metric_variants.csv", index=False)
        print(acc.round(5).to_string(), flush=True)
    else:
        acc = pd.read_csv(TABLES / "metric_variants.csv")
    best_s = acc[acc.variant == "S"].sort_values(["passes", "F_med"], ascending=[False, True]).iloc[0]
    zg = {k: v[: a.ngrad] for k, v in z.items()}
    nlg, dg = nl[: a.ngrad], d[: a.ngrad]
    cfg2d = mono_table()[zg["cfg"]] > 0
    g = pd.concat([gradients(nlg, dg, zg, cfg2d, "I"),
                   gradients(nlg, dg, zg, cfg2d, "S", best_s.tau, best_s.kappa)])
    g.to_csv(TABLES / "metric_gradients_raw.csv", index=False)
    # exclude derivatives too small to resolve with a 0.05 nm FD of the exact metrics
    thr = {"fwhm": 1e-6, "theta_res": 1e-5, "S": 1e-3}
    gs = grad_summary(g, thr)
    gs["tau"], gs["kappa"] = np.where(gs.variant == "S", best_s.tau, np.nan), np.where(
        gs.variant == "S", best_s.kappa, np.nan)
    gs.to_csv(TABLES / "metric_gradients.csv", index=False)
    print(gs.round(4).to_string())


if __name__ == "__main__":
    main()
