"""End-to-end design-tool runs.

* all 10 presets, each with a sensible target: the median-FoM dataset design whose n_h is within
  ±0.005 of the preset and whose Δn has the same sign (rounded S and FWHM);
* one deliberately impossible target (S = 150 deg/RIU);
* one rules-mode query (S >= 55, Rmin <= 0.1, minimise FWHM).
Checks: completes, returned designs have thicknesses inside bounds; designs marked successful have valid
dips with R_min <= 0.1. Writes results/tables/e2e_design.csv.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from plasmoforge.data import bounds, load_dataset
from plasmoforge.design import main as design_main
from plasmoforge.materials import load_samples
from plasmoforge.settings import RESULTS, TABLES


def sensible_target(z, nh, nd):
    sel = (np.abs(z["n_h"] - nh) <= 0.005) & (np.sign(z["n_d"] - z["n_h"]) == np.sign(nd - nh))
    if sel.sum() < 5:
        sel = np.abs(z["n_h"] - nh) <= 0.01
    fom = z["FoM"][sel]
    i = np.nonzero(sel)[0][np.argsort(fom)[len(fom) // 2]]
    return round(float(z["S"][i]), 1), round(float(z["fwhm"][i]), 4)


def check(rep):
    b = bounds()
    issues = []
    for r in rep["designs"]:
        t = r["thickness_nm"]
        if not (b[0, 0] - 1e-6 <= t["buffer"] <= b[0, 1] + 1e-6 and b[1, 0] - 1e-6 <= t["metal"] <= b[1, 1] + 1e-6):
            issues.append(f"{r['config']}: thickness out of range")
        if r["success"] and not (r["achieved"]["valid"] and r["achieved"]["R_min"] <= 0.1):
            issues.append(f"{r['config']}: success without valid dip")
    return issues


def main():
    z = load_dataset()
    rows = []
    base = RESULTS / "designs" / "e2e"
    jobs = []
    for name, s in load_samples().items():
        S, F = sensible_target(z, s.n_healthy, s.n_diseased)
        jobs.append((name, ["--preset", name, "--S", str(S), "--fwhm", str(F)]))
    jobs.append(("impossible_S150", ["--preset", "adrenal_pc12", "--S", "150", "--fwhm", "0.02"]))
    jobs.append(("rules_jurkat", ["--preset", "blood_jurkat", "--rule", "S>=55", "--rule", "Rmin<=0.1",
                                  "--objective", "min_fwhm"]))
    for name, args in jobs:
        try:
            rep = design_main(args + ["--out", str(base / name)] + sys.argv[1:])
            iss = check(rep)
            top = rep["designs"][0]
            rows.append(dict(case=name, args=" ".join(args), completed=True, any_success=rep["any_success"],
                             n_returned=len(rep["designs"]), best=top["config"],
                             best_S=top["achieved"]["S_deg_per_RIU"], best_fwhm=top["achieved"]["FWHM_deg"],
                             best_Rmin=top["achieved"]["R_min"], best_valid=top["achieved"]["valid"],
                             best_yield=top["robustness_pm5pct"]["yield_"], note=top["feasibility_note"],
                             issues="; ".join(iss)))
        except Exception as e:  # report, do not hide
            rows.append(dict(case=name, args=" ".join(args), completed=False, issues=repr(e)))
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "e2e_design.csv", index=False)
    print(df.to_string())
    ok = df.completed.all() and (df.issues.fillna("") == "").all()
    print("E2E OK" if ok else "E2E ISSUES")


if __name__ == "__main__":
    main()
