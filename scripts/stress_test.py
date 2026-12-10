"""Stress test of the design tool on realistic problems and edge cases, with independent verification.

Every design the tool returns is re-measured by ``scripts/indep_check.py`` (third-party ``tmm`` package +
a brute-force dip analysis that shares no code with plasmoforge). For each query we record whether the tool
behaved sensibly (graceful error vs crash vs silent nonsense) and whether its reported numbers and success
claims survive independent re-measurement. For target queries where the tool reports no success,
differential evolution is run on the most flexible configurations to look for false negatives.

Run: ``python scripts/stress_test.py [--jobs 10] [--only R1,E3] [--skip-de]``
Writes results/tables/stress_queries.csv, stress_designs.csv, stress_final_designs.csv.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).parent))
import indep_check as ic  # noqa: E402

from plasmoforge.settings import ROOT, TABLES  # noqa: E402

OUT = ROOT / "runs" / "stress"
TOL = dict(S=0.03, fwhm=0.10, R_min=0.05)
BOUNDS = dict(buffer=(500, 2500), metal=(15, 50), bsa=(2, 10))

P = {  # sample presets
    "skin_basal": (1.360, 1.380), "cervical_hela": (1.368, 1.392), "blood_jurkat": (1.376, 1.390),
    "adrenal_pc12": (1.381, 1.395), "breast_mda_mb_231": (1.385, 1.399), "breast_mcf7": (1.387, 1.401),
    "malaria_ring": (1.408, 1.396), "malaria_trophozoite": (1.408, 1.381), "malaria_schizont": (1.408, 1.371),
    "water_like_generic": (1.333, 1.343)}


def queries():
    """(id, group, description, argv, expectation). expectation: 'designs' | 'error' | 'infeasible'."""
    q = []
    # R1: a generic lab target for every disease preset
    for i, p in enumerate(P):
        q.append((f"R1.{i}", "real", f"{p}: S=55, FWHM=0.05", ["--preset", p, "--S", "55", "--fwhm", "0.05"], "designs"))
    # R2: high-performance narrow-dip targets (Ag-type LRSPR) for cancer and malaria
    q += [("R2.0", "real", "adrenal_pc12: narrow dip S=57, FWHM=0.02", ["--preset", "adrenal_pc12", "--S", "57", "--fwhm", "0.02"], "designs"),
          ("R2.1", "real", "malaria_ring: narrow dip S=55, FWHM=0.02", ["--preset", "malaria_ring", "--S", "55", "--fwhm", "0.02"], "designs"),
          ("R2.2", "real", "water_like: narrow dip S=50, FWHM=0.015", ["--preset", "water_like_generic", "--S", "50", "--fwhm", "0.015"], "designs"),
          ("R2.3", "real", "skin_basal: wide Cu-type dip S=50, FWHM=0.3", ["--preset", "skin_basal", "--S", "50", "--fwhm", "0.3"], "designs")]
    # R3: material restrictions a lab would impose
    q += [("R3.0", "real", "gold only (biocompatible), breast_mcf7, S=55 FWHM=0.08", ["--preset", "breast_mcf7", "--S", "55", "--fwhm", "0.08", "--metals", "Au"], "designs"),
          ("R3.1", "real", "graphene top required, cervical_hela, S=55 FWHM=0.05", ["--preset", "cervical_hela", "--S", "55", "--fwhm", "0.05", "--top", "graphene"], "designs"),
          ("R3.2", "real", "CYTOP buffer forced at n=1.38 (index mismatch), adrenal_pc12", ["--preset", "adrenal_pc12", "--S", "55", "--fwhm", "0.05", "--buffers", "CYTOP"], "designs"),
          ("R3.3", "real", "Cu + 1-2 layer MoS2, blood_jurkat, S=55 FWHM=0.15", ["--preset", "blood_jurkat", "--S", "55", "--fwhm", "0.15", "--metals", "Cu", "--top", "MoS2", "--layers", "1,2"], "designs")]
    # I: physically impossible / out-of-reach targets
    q += [("I.0", "infeasible", "conventional-SPR sensitivity S=150", ["--preset", "blood_jurkat", "--S", "150", "--fwhm", "0.05"], "infeasible"),
          ("I.1", "infeasible", "FWHM=0.001 (10x narrower than any LRSPR dip)", ["--preset", "adrenal_pc12", "--S", "55", "--fwhm", "0.001"], "infeasible"),
          ("I.2", "infeasible", "conventional-SPR paper numbers S=200, FWHM=3", ["--preset", "skin_basal", "--S", "200", "--fwhm", "3"], "infeasible"),
          ("I.3", "infeasible", "S=20 (below LRSPR range)", ["--preset", "breast_mcf7", "--S", "20", "--fwhm", "0.05"], "infeasible")]
    # E: edge cases and bad input
    q += [("E1", "edge", "n_h = n_d (no index change)", ["--nh", "1.38", "--nd", "1.38", "--S", "55", "--fwhm", "0.05"], "error"),
          ("E2", "edge", "tiny dn = 0.0005 (below training 0.002)", ["--nh", "1.38", "--nd", "1.3805", "--S", "55", "--fwhm", "0.05"], "designs"),
          ("E3", "edge", "large dn = 0.06 (above training 0.04)", ["--nh", "1.36", "--nd", "1.42", "--S", "55", "--fwhm", "0.05"], "designs"),
          ("E4", "edge", "n_h = 1.30 (below training range / all buffers)", ["--nh", "1.30", "--nd", "1.31", "--S", "55", "--fwhm", "0.05"], "designs"),
          ("E5", "edge", "n_h = 1.45 (above training range / all buffers)", ["--nh", "1.45", "--nd", "1.46", "--S", "55", "--fwhm", "0.05"], "designs"),
          ("E6", "edge", "sample index above prism (n=1.52, no TIR)", ["--nh", "1.52", "--nd", "1.53", "--S", "55", "--fwhm", "0.05"], "error"),
          ("E7", "edge", "FWHM target = 0", ["--preset", "blood_jurkat", "--S", "55", "--fwhm", "0"], "error"),
          ("E8", "edge", "negative FWHM target", ["--preset", "blood_jurkat", "--S", "55", "--fwhm", "-0.05"], "error"),
          ("E9", "edge", "negative S target", ["--preset", "blood_jurkat", "--S", "-55", "--fwhm", "0.05"], "error"),
          ("E10", "edge", "R_min target 0.3 (must be clamped to 0.1)", ["--preset", "blood_jurkat", "--S", "55", "--fwhm", "0.05", "--rmin", "0.3"], "designs"),
          ("E11", "edge", "R_min target 0 (perfect coupling)", ["--preset", "blood_jurkat", "--S", "55", "--fwhm", "0.05", "--rmin", "0"], "designs"),
          ("E12", "edge", "unknown metal 'Pt'", ["--preset", "blood_jurkat", "--S", "55", "--fwhm", "0.05", "--metals", "Pt"], "error"),
          ("E13", "edge", "lower-case material 'ag'", ["--preset", "blood_jurkat", "--S", "55", "--fwhm", "0.05", "--metals", "ag"], "error"),
          ("E14", "edge", "mixed valid + unknown metal 'Ag,Pt'", ["--preset", "blood_jurkat", "--S", "55", "--fwhm", "0.05", "--metals", "Ag,Pt"], "error"),
          ("E15", "edge", "2D layer count 7 (allowed 1-5)", ["--preset", "blood_jurkat", "--S", "55", "--fwhm", "0.05", "--top", "WS2", "--layers", "7"], "error"),
          ("E16", "edge", "unknown preset", ["--preset", "lung_a549", "--S", "55", "--fwhm", "0.05"], "error"),
          ("E17", "edge", "determinism: repeat of R1.2", ["--preset", "blood_jurkat", "--S", "55", "--fwhm", "0.05"], "designs"),
          ("E18", "edge", "very wide FWHM=2 deg", ["--preset", "skin_basal", "--S", "55", "--fwhm", "2"], "infeasible")]
    # M: rules mode
    q += [("M1", "rules", "blood_jurkat: S>=55, narrowest dip", ["--preset", "blood_jurkat", "--rule", "S>=55", "--objective", "min_fwhm"], "designs"),
          ("M2", "rules", "malaria_trophozoite: max FoM, FWHM<=0.03", ["--preset", "malaria_trophozoite", "--rule", "FWHM<=0.03", "--rule", "Rmin<=0.1", "--objective", "max_fom"], "designs"),
          ("M3", "rules", "contradictory: S>=100", ["--preset", "skin_basal", "--rule", "S>=100", "--objective", "min_fwhm"], "infeasible"),
          ("M4", "rules", "bad rule syntax 'S=>55'", ["--preset", "skin_basal", "--rule", "S=>55"], "error"),
          ("M5", "rules", "water_like: max S with FWHM<=0.05", ["--preset", "water_like_generic", "--rule", "FWHM<=0.05", "--objective", "max_s"], "designs")]
    return q


def run_query(qid, argv, jobs):
    from plasmoforge import design

    out = OUT / qid
    buf = io.StringIO()
    t0 = time.time()
    status, msg, rep = "ok", "", None
    try:
        with contextlib.redirect_stdout(buf):
            rep = design.main(argv + ["--jobs", str(jobs), "--out", str(out)])
    except SystemExit as e:
        status, msg = "graceful_error", str(e)
    except Exception as e:  # noqa: BLE001 - recorded as a crash
        status, msg = "crash", f"{type(e).__name__}: {e} @ " + traceback.format_exc().strip().splitlines()[-3].strip()
    return status, msg, rep, time.time() - t0


def verify(d, nh, nd):
    th = d["thickness_nm"]
    try:
        m = ic.measure(d["config"], th["buffer"], th["metal"], th["top"], nh, nd)
    except Exception as e:  # noqa: BLE001
        m = dict(valid=False, why=f"indep error {e!r}")
    return m


def de_search(cfg_name, S, F, R, nh, nd):
    from plasmoforge.baselines import _de_one
    from plasmoforge.configs import by_name
    from plasmoforge.design import exact
    from plasmoforge.settings import physics
    from plasmoforge.success import success

    c = by_name(cfg_name)
    (db, dm, dbsa), _, _ = _de_one(c.idx, S, F, R, nh, nd, 0)
    b = np.array([physics()["bounds_nm"][k] for k in ("buffer", "metal", "bsa")], float)
    U = ((np.array([db, dm, dbsa]) - b[:, 0]) / (b[:, 1] - b[:, 0]))[None]
    m, dd = exact(np.array([c.idx]), U, nh, nd)
    ok = bool(success(m, dict(S=np.array([S]), fwhm=np.array([F]), R_min=np.array([R])))[0])
    return dict(config=cfg_name, de_success=ok, S=float(m["S"][0]), fwhm=float(m["fwhm"][0]),
                R_min=float(m["R_min"][0]), valid=bool(m["valid"][0]), d=[float(x) for x in dd[0]])


DE_CFGS = ["MgF2/Ag/BSA", "LiF/Ag/BSA", "MgF2/Au/BSA", "MgF2/Cu/BSA", "CYTOP/Ag/BSA", "TeflonAF/Ag/BSA",
           "LiF/Cu/BSA", "CYTOP/Cu/BSA"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--only")
    ap.add_argument("--skip-de", action="store_true")
    ap.add_argument("--skip-final", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for the output tables (e.g. a re-run of a subset)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    qs = queries()
    if a.only:
        keep = set(a.only.split(","))
        qs = [x for x in qs if x[0] in keep or x[0].split(".")[0] in keep]
    qrows, drows = [], []
    reports = {}
    for qid, grp, desc, argv, expect in qs:
        status, msg, rep, sec = run_query(qid, argv, a.jobs)
        reports[qid] = rep
        print(f"[{qid}] {status:15s} {sec:6.1f}s {desc} {msg[:120]}", flush=True)
        row = dict(id=qid, group=grp, description=desc, argv=" ".join(argv), expectation=expect, status=status,
                   message=msg[:300], seconds=round(sec, 1))
        if rep is not None:
            qq = rep["query"]
            nh, nd = qq["n_h"], qq["n_d"]
            ds = rep["designs"]
            vs = Parallel(n_jobs=a.jobs)(delayed(verify)(d, nh, nd) for d in ds)
            restrict = {k: qq[k] for k in ("metals", "buffers", "top")}
            n_succ_claim, n_succ_indep, n_mismatch = 0, 0, 0
            for d, v in zip(ds, vs):
                ach, th = d["achieved"], d["thickness_nm"]
                asked = d.get("asked")
                if asked:
                    e = lambda key, val: (abs(val - asked[key]) / abs(asked[key])) if asked[key] else np.nan
                    ind_ok = bool(v.get("valid") and v["R_min"] <= 0.1
                                  and abs(v["S"] - asked["S_deg_per_RIU"]) / abs(asked["S_deg_per_RIU"]) <= TOL["S"]
                                  and abs(v["fwhm"] - asked["FWHM_deg"]) / asked["FWHM_deg"] <= TOL["fwhm"]
                                  and abs(v["R_min"] - asked["R_min"]) <= TOL["R_min"])
                else:
                    ind_ok = None
                in_bounds = (BOUNDS["buffer"][0] - 1e-6 <= th["buffer"] <= BOUNDS["buffer"][1] + 1e-6
                             and BOUNDS["metal"][0] - 1e-6 <= th["metal"] <= BOUNDS["metal"][1] + 1e-6
                             and (d["top"] != "BSA" or BOUNDS["bsa"][0] - 1e-6 <= th["top"] <= BOUNDS["bsa"][1] + 1e-6))
                honours = all(r is None or d[{"metals": "metal", "buffers": "buffer", "top": "top"}[k]] in r.split(",")
                              for k, r in restrict.items())
                agree = None
                if ach["valid"] and v.get("valid") is not None and np.isfinite(v.get("fwhm", np.nan)):
                    agree = bool(abs(ach["theta_res_deg"] - v["theta_res"]) <= 2e-3
                                 and abs(ach["FWHM_deg"] - v["fwhm"]) / v["fwhm"] <= 0.01
                                 and abs(ach["R_min"] - v["R_min"]) <= 2e-3
                                 and abs(ach["S_deg_per_RIU"] - v["S"]) / abs(v["S"]) <= 0.01)
                if ach["valid"] != v.get("valid"):
                    agree = False
                n_succ_claim += d["success"]
                n_succ_indep += bool(ind_ok)
                n_mismatch += (asked is not None and bool(ind_ok) != d["success"])
                rb = d["robustness_pm5pct"]
                drows.append(dict(
                    id=qid, rank=d["rank"], config=d["config"], d_buffer=th["buffer"], d_metal=th["metal"], d_top=th["top"],
                    in_bounds=in_bounds, honours_restrictions=honours, success_claimed=d["success"],
                    success_indep=ind_ok, tool_valid=ach["valid"], indep_valid=v.get("valid"), indep_why=v.get("why", ""),
                    S_tool=ach["S_deg_per_RIU"], S_indep=v.get("S"), fwhm_tool=ach["FWHM_deg"], fwhm_indep=v.get("fwhm"),
                    Rmin_tool=ach["R_min"], Rmin_indep=v.get("R_min"), theta_tool=ach["theta_res_deg"],
                    theta_indep=v.get("theta_res"), Rmin_diseased_indep=v.get("R_min_d"),
                    fwhm_diseased_indep=v.get("fwhm_d"), numbers_agree=agree, yield_pm5=rb.get("yield_"),
                    note=d["feasibility_note"][:160]))
            row.update(n_designs=len(ds), distinct_combos=len({(d["buffer"], d["metal"], d["top"]) for d in ds}) == len(ds),
                       any_success_claimed=rep["any_success"], n_success_claimed=n_succ_claim,
                       n_success_indep=n_succ_indep, claim_mismatches=n_mismatch,
                       n_numbers_disagree=sum(1 for r in drows if r["id"] == qid and r["numbers_agree"] is False),
                       all_in_bounds=all(r["in_bounds"] for r in drows if r["id"] == qid),
                       all_honour_restrictions=all(r["honours_restrictions"] for r in drows if r["id"] == qid),
                       top_config=ds[0]["config"] if ds else "", top_note=ds[0]["feasibility_note"][:200] if ds else "")
            # false-negative search: target mode, no success claimed
            if not a.skip_de and qq.get("rules") is None and not rep["any_success"] and qq["S"] and qq["fwhm"] and qq["fwhm"] > 0:
                cand = [c for c in DE_CFGS if all(r is None or c.split("/")[{"buffers": 0, "metals": 1, "top": 2}[k]] in r.split(",")
                                                  for k, r in restrict.items())]
                t0 = time.time()
                res = Parallel(n_jobs=min(a.jobs, len(cand) or 1))(
                    delayed(de_search)(c, qq["S"], qq["fwhm"], qq["rmin"], nh, nd) for c in cand) if cand else []
                row.update(de_configs_tried=len(res), de_found_success=any(r["de_success"] for r in res),
                           de_best=json.dumps(min(res, key=lambda r: (not r["de_success"], abs(r["S"] - qq["S"]) / qq["S"] + abs(np.log(max(r["fwhm"], 1e-9) / qq["fwhm"])) if r["valid"] else 1e9)), default=float)[:300] if res else "",
                           de_seconds=round(time.time() - t0, 1))
                print(f"      DE false-negative search: {row['de_found_success']} ({len(res)} configs, {row['de_seconds']}s)", flush=True)
        qrows.append(row)
        pd.DataFrame(qrows).to_csv(TABLES / f"stress_queries{a.tag}.csv", index=False)
        pd.DataFrame(drows).to_csv(TABLES / f"stress_designs{a.tag}.csv", index=False)
    # determinism: E17 repeats R1.2
    if reports.get("E17") and reports.get("R1.2"):
        same = [(x["config"], x["thickness_nm"]) for x in reports["E17"]["designs"]] == \
               [(x["config"], x["thickness_nm"]) for x in reports["R1.2"]["designs"]]
        print(f"determinism (E17 == R1.2): {same}")
        for r in qrows:
            if r["id"] == "E17":
                r["deterministic"] = same
        pd.DataFrame(qrows).to_csv(TABLES / f"stress_queries{a.tag}.csv", index=False)
    # independent re-verification of every published final design
    if not a.skip_final:
        f = pd.read_csv(TABLES / "final_designs.csv")
        vs = Parallel(n_jobs=a.jobs)(delayed(ic.measure)(r.config, r.d_buffer, r.d_metal, r.d_top, r.n_h, r.n_d)
                                     for r in f.itertuples())
        g = f[["preset", "family", "config", "d_buffer", "d_metal", "d_top", "theta_res", "S", "fwhm", "R_min", "FoM", "ok"]].copy()
        for k in ("theta_res", "S", "fwhm", "R_min", "R_min_d", "fwhm_d", "valid", "why"):
            g[k + "_indep"] = [v.get(k) for v in vs]
        g.to_csv(TABLES / f"stress_final_designs{a.tag}.csv", index=False)
        print(f"final designs re-verified: {len(g)}")


if __name__ == "__main__":
    main()
