"""Independent re-check of the network's test-split claims on a random sample.

For N random test targets: NN proposal (final model, no refinement) -> thicknesses -> metrics from
scripts/indep_check.py (third-party tmm + own dip analysis) -> success against the dataset target.
Compares with the success flags evaluate.py stored in results/tables/nn_test_nn_final_seed1_rows.csv.
Run: ``python scripts/indep_test_sample.py [--n 80] [--jobs 4]`` -> results/tables/indep_test_sample.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).parent))
import indep_check as ic  # noqa: E402

from plasmoforge.configs import all_configs  # noqa: E402
from plasmoforge.data import features, load_dataset  # noqa: E402
from plasmoforge.design import MODEL_DIR, load_model  # noqa: E402
from plasmoforge.sampler import design_arrays  # noqa: E402
from plasmoforge.settings import TABLES, physics  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    rows = pd.read_csv(TABLES / "nn_test_nn_final_seed1_rows.csv")
    pick = rows.sample(a.n, random_state=7).sort_values("row")
    data = load_dataset()
    idx = pick["row"].to_numpy()
    model, norm, heads = load_model(MODEL_DIR)
    X = features(data, idx, norm, getattr(model, "drop_theta_c", False))
    U = model(np.asarray(X, np.float32), training=False).numpy().astype(np.float64)
    U = U if U.ndim == 2 else U[:, 0]
    b = np.array([physics()["bounds_nm"][k] for k in ("buffer", "metal", "bsa")], float)
    d = b[:, 0] + U * (b[:, 1] - b[:, 0])
    cfg = data["cfg"][idx]
    _, dd = design_arrays(cfg, d[:, 0], d[:, 1], d[:, 2])
    names = [all_configs()[c].name for c in cfg]
    vs = Parallel(n_jobs=a.jobs)(delayed(ic.measure)(names[i], *dd[i], data["n_h"][j], data["n_d"][j])
                                 for i, j in enumerate(idx))
    out = []
    for i, (j, v) in enumerate(zip(idx, vs)):
        S_t, F_t, R_t = data["S"][j], data["fwhm"][j], data["R_min"][j]
        ok = bool(v["valid"] and v["R_min"] <= 0.1 and abs(v["S"] - S_t) / abs(S_t) <= 0.03
                  and abs(v["fwhm"] - F_t) / F_t <= 0.10 and abs(v["R_min"] - R_t) <= 0.05)
        out.append(dict(row=j, config=names[i], n_h=data["n_h"][j], n_d=data["n_d"][j], S_t=S_t, fwhm_t=F_t,
                        R_min_t=R_t, S_indep=v["S"], fwhm_indep=v["fwhm"], R_min_indep=v["R_min"],
                        R_min_d_indep=v.get("R_min_d"), valid_indep=v["valid"], why=v["why"],
                        success_indep=ok, success_claimed=bool(pick["success_nn"].iloc[i])))
    df = pd.DataFrame(out)
    df.to_csv(TABLES / "indep_test_sample.csv", index=False)
    agree = (df.success_indep == df.success_claimed).mean()
    print(f"n={len(df)}  claimed NN success {df.success_claimed.mean():.3f}  independent {df.success_indep.mean():.3f}  "
          f"per-target agreement {agree:.3f}")
    print(df[df.success_indep != df.success_claimed].to_string())


if __name__ == "__main__":
    main()
