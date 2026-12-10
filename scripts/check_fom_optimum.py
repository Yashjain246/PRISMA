"""Cross-check of the FoM optimiser: scipy differential evolution (large budget) maximising
the exact FoM with R_min <= 0.1 and a valid dip, for a few (preset, configuration) pairs.
Writes results/tables/fom_check_de.csv. Run: python scripts/check_fom_optimum.py [--jobs 8]
"""
import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import differential_evolution

from plasmoforge.configs import by_name, mono_table
from plasmoforge.data import bounds
from plasmoforge.materials import load_samples
from plasmoforge.metrics_np import measure_batch
from plasmoforge.sampler import design_arrays
from plasmoforge.settings import TABLES

CASES = [("malaria_trophozoite", "MgF2/Ag/BSA"), ("malaria_trophozoite", "MgF2/Ag/WS2x1"),
         ("malaria_ring", "MgF2/Ag/BSA"), ("malaria_ring", "MgF2/Ag/WS2x1"),
         ("blood_jurkat", "MgF2/Ag/BSA"), ("blood_jurkat", "MgF2/Ag/WS2x1")]


def run(preset, name, seed=0):
    s = load_samples()[preset]
    c = by_name(name)
    b = bounds()
    is2d = mono_table()[c.idx] > 0
    bn = [tuple(b[0]), tuple(b[1])] + ([] if is2d else [tuple(b[2])])

    def f(X):
        X = np.atleast_2d(X)
        n = X.shape[1]
        nl, d = design_arrays(np.full(n, c.idx), X[0], X[1], X[2] if not is2d else np.full(n, 5.0))
        m = measure_batch(nl, d, s.n_healthy, s.n_diseased)
        ok = m["valid"] & (m["R_min"] <= 0.1)
        return np.where(ok, -np.nan_to_num(m["FoM"]), 1e4)

    r = differential_evolution(f, bn, popsize=30, maxiter=150, seed=seed, polish=False, vectorized=True,
                               updating="deferred", tol=0)
    x = r.x
    nl, d = design_arrays(np.array([c.idx]), x[0], x[1], x[2] if not is2d else 5.0)
    m = measure_batch(nl, d, s.n_healthy, s.n_diseased)
    return dict(preset=preset, config=name, d_buffer=x[0], d_metal=x[1], d_top=d[0, 2], FoM=float(m["FoM"][0]),
                S=float(m["S"][0]), fwhm=float(m["fwhm"][0]), R_min=float(m["R_min"][0]), valid=bool(m["valid"][0]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    rows = Parallel(n_jobs=a.jobs)(delayed(run)(p, n) for p, n in CASES)
    fm = pd.read_csv(TABLES / "fom_map.csv")
    df = pd.DataFrame(rows)
    df["FoM_tool"] = [fm[(fm.preset == r.preset) & (fm.config == r.config)].FoM.iloc[0] for r in df.itertuples()]
    df.to_csv(TABLES / "fom_check_de.csv", index=False)
    print(df.round(4).to_string())
