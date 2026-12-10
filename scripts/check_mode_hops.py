"""Measure dip continuity on the dataset: dip angle at n_mid = (n_h + n_d)/2 vs the midpoint angle.

nonlin = |theta_mid - (theta_h + theta_d)/2| / |theta_d - theta_h|  (0 for a linear shift; ~0.5 for a hop)
"""
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from plasmoforge.metrics_np import find_dips
from plasmoforge.sampler import design_arrays
from plasmoforge.tmm_np import critical_angle_deg, stack


def mid_theta(cfg, db, dm, dbsa, nh, nd):
    nl, d = design_arrays(cfg, db, dm, dbsa)
    nm = 0.5 * (nh + nd)
    r = find_dips(stack(1.51508, nl, nm), d, critical_angle_deg(nm, 1.51508))
    return r.theta_res


if __name__ == "__main__":
    z = np.load("data/dataset.npz")
    n = len(z["cfg"])
    idx = np.array_split(np.arange(n), 200)
    t0 = time.time()
    with ProcessPoolExecutor(10) as ex:
        parts = list(ex.map(mid_theta, *[[z[k][i] for i in idx] for k in ("cfg", "d_buffer", "d_metal", "d_bsa", "n_h", "n_d")]))
    th_mid = np.concatenate(parts)
    dth = z["theta_res_d"] - z["theta_res"]
    nonlin = np.abs(th_mid - 0.5 * (z["theta_res"] + z["theta_res_d"])) / np.abs(dth)
    np.save("data/dataset_theta_mid.npy", th_mid)
    print(f"{time.time() - t0:.0f}s; nonlinearity percentiles 50/90/99/99.9/max:",
          np.percentile(nonlin, [50, 90, 99, 99.9, 100]).round(4))
    for thr in (0.05, 0.1, 0.15, 0.25):
        print(f"  nonlin > {thr}: {(nonlin > thr).sum()}  (of which S>100: {((nonlin > thr) & (z['S'] > 100)).sum()})")
    print("S>100 rows nonlin min:", nonlin[z["S"] > 100].min().round(3))
    fr = z["fwhm_d"] / z["fwhm"]
    print("fwhm ratio pct (all):", np.percentile(fr, [1, 50, 99]).round(2))
