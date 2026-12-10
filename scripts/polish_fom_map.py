"""Polish step: differential evolution on every (preset, configuration) cell of
results/tables/fom_map.csv, maximising the exact FoM subject to a valid dip and R_min <= 0.1.
DE starts from a population that contains the tool's design (x0), so a cell can only improve.

Why: the gradient rules-mode optimiser (60 steps, 3 NN starts) under-estimated the best FoM by up to 2x
where the optimum lies on the R_min = 0.1 boundary (scripts/check_fom_optimum.py,
results/tables/fom_check_de.csv). Keeps the tool's value in column FoM_tool.
Run: python scripts/polish_fom_map.py [--jobs 10]; then python scripts/final_designs.py --plot-only
"""
import argparse
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import differential_evolution

from plasmoforge.configs import all_configs, mono_table
from plasmoforge.data import bounds
from plasmoforge.metrics_np import measure_batch
from plasmoforge.sampler import design_arrays
from plasmoforge.settings import TABLES


def polish(cfg, nh, nd, x_tool, seed=0):
    b = bounds()
    is2d = mono_table()[cfg] > 0
    bn = [tuple(b[0]), tuple(b[1])] + ([] if is2d else [tuple(b[2])])
    x0 = np.clip(x_tool[: len(bn)], [lo for lo, _ in bn], [hi for _, hi in bn])

    def f(X):
        X = np.atleast_2d(X)
        n = X.shape[1]
        nl, d = design_arrays(np.full(n, cfg), X[0], X[1], X[2] if not is2d else np.full(n, 5.0))
        m = measure_batch(nl, d, nh, nd)
        return np.where(m["valid"] & (m["R_min"] <= 0.1), -np.nan_to_num(m["FoM"]), 1e4)

    r = differential_evolution(f, bn, popsize=15, maxiter=60, seed=seed, polish=False, vectorized=True,
                               updating="deferred", tol=0, x0=x0)
    x = r.x
    nl, d = design_arrays(np.array([cfg]), x[0], x[1], x[2] if not is2d else 5.0)
    m = measure_batch(nl, d, nh, nd)
    return d[0], {k: float(np.asarray(m[k])[0]) for k in ("theta_res", "S", "fwhm", "R_min", "FoM")}, \
        bool(m["valid"][0] and m["R_min"][0] <= 0.1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=10)
    a = ap.parse_args()
    t0 = time.time()
    path = TABLES / "fom_map.csv"
    fm = pd.read_csv(path)
    if "FoM_tool" not in fm:
        fm["FoM_tool"] = fm["FoM"]
    res = Parallel(n_jobs=a.jobs, verbose=5)(
        delayed(polish)(int(r.cfg), r.n_h, r.n_d, np.array([r.d_buffer, r.d_metal, r.d_top]))
        for r in fm.itertuples())
    better = 0
    for i, (d, m, ok) in enumerate(res):
        cur = fm.at[i, "FoM"] if fm.at[i, "ok"] else -np.inf
        if ok and m["FoM"] > (cur if np.isfinite(cur) else -np.inf):
            fm.loc[i, ["d_buffer", "d_metal", "d_top"]] = d
            for k, v in m.items():
                fm.at[i, k] = v
            fm.at[i, "ok"] = True
            fm.at[i, "method"] = "tool+DE"
            better += 1
        else:
            fm.at[i, "method"] = "tool"
    fm.loc[~fm.ok.astype(bool), "FoM"] = np.nan
    fm.to_csv(path, index=False)
    fam = fm[fm.family.fillna("") != ""].copy()
    fam["family"] = fam.family.str[0]
    fam.sort_values(["preset", "family", "FoM"], ascending=[True, True, False]).to_csv(
        TABLES / "final_designs.csv", index=False)
    print(f"{better} of {len(fm)} cells improved by DE; valid cells {int(fm.ok.sum())}; {time.time() - t0:.0f}s")
    print("median FoM gain on cells valid before:",
          float(np.nanmedian((fm.FoM / fm.FoM_tool)[fm.FoM_tool.notna()])))
