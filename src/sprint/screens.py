"""Physics screens (Phase 2.6): buffer matching and top-layer FoM ranking (CLAUDE.md B8).

Each screen grid-searches buffer and metal thickness with the exact metrics, then polishes the best
grid point with Nelder-Mead. Two settings are run:

* ``legacy``: metal ≥ 10 nm, R_min < 0.3 (comparable with the old reference screens);
* ``project``: metal ≥ 15 nm, R_min ≤ 0.1 (project rules).

Run: ``python -m sprint.screens``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize
from scipy.stats import spearmanr

from .materials import load_materials
from .metrics_np import SHALLOW, measure_batch
from .settings import ROOT, TABLES

N_PRISM = 1.51508
SETTINGS = {
    "legacy": dict(metal_min=10.0, rmin_max=0.3, buffer=(500.0, 3000.0)),
    "project": dict(metal_min=15.0, rmin_max=0.1, buffer=(500.0, 2500.0)),
}
# FoM from the earlier screens (CLAUDE.md B8), BK7/MgF2/metal/top, 1.38 -> 1.39
B8_FOM = {
    "Ag": dict(none=7750, BSA=7538, WSe2=5695, WS2=5662, MoS2=4279, graphene=4210, MoSe2=2879, MXene=865),
    "Au": dict(none=1704, BSA=1638, WS2=980, WSe2=970, graphene=943, MoSe2=926, MoS2=920, MXene=633),
}


def _valid(m, rmin_max):
    """Validity with a custom R_min threshold (all other checks unchanged)."""
    return ((m["reason"] & ~SHALLOW) == 0) & (m["R_min"] < rmin_max)


def _eval(layers_n, d_top, db, dm, nh, nd, rmin_max, objective):
    n = len(db)
    nl = np.repeat(np.asarray(layers_n)[None], n, 0)
    d = np.stack([db, dm] + ([np.full(n, d_top)] if nl.shape[1] == 3 else []), 1)
    m = measure_batch(nl, d, nh, nd, N_PRISM)
    ok = _valid(m, rmin_max)
    score = m["FoM"] if objective == "fom" else -m["fwhm"]
    return np.where(ok, score, -np.inf), m


def optimise(layers_n, d_top, nh, nd, setting, objective="fom", n_jobs=-1):
    """Best (buffer, metal) for a fixed stack; returns dict with metrics or None if nothing valid."""
    s = SETTINGS[setting]
    DB, DM = np.meshgrid(np.arange(s["buffer"][0], s["buffer"][1] + 1, 100.0),
                         np.arange(s["metal_min"], 50.01, 1.0), indexing="ij")
    db, dm = DB.ravel(), DM.ravel()
    chunks = np.array_split(np.arange(len(db)), 12)
    res = Parallel(n_jobs=n_jobs)(
        delayed(_eval)(layers_n, d_top, db[c], dm[c], nh, nd, s["rmin_max"], objective) for c in chunks)
    score = np.concatenate([r[0] for r in res])
    if not np.isfinite(score).any():
        return None
    k = int(np.argmax(score))
    lo = np.array([s["buffer"][0], s["metal_min"]])
    hi = np.array([s["buffer"][1], 50.0])

    def f(x):
        x = np.clip(x, lo, hi)
        v, _ = _eval(layers_n, d_top, x[:1], x[1:], nh, nd, s["rmin_max"], objective)
        return -v[0] if np.isfinite(v[0]) else 1e12

    opt = minimize(f, [db[k], dm[k]], method="Nelder-Mead",
                   options=dict(xatol=0.5, fatol=1e-3, maxiter=200, initial_simplex=[
                       [db[k], dm[k]], [db[k] + 50, dm[k]], [db[k], dm[k] + 0.5]]))
    x = np.clip(opt.x, lo, hi) if opt.fun < -score[k] else np.array([db[k], dm[k]])
    _, m = _eval(layers_n, d_top, x[:1], x[1:], nh, nd, s["rmin_max"], objective)
    return dict(d_buffer=x[0], d_metal=x[1], theta_res=m["theta_res"][0], R_min=m["R_min"][0],
                fwhm=m["fwhm"][0], S=m["S"][0], FoM=m["FoM"][0])


def buffer_screen(setting: str) -> pd.DataFrame:
    """Narrowest valid FWHM per metal x buffer at n_sample 1.335 and 1.38 (dn = +0.01 for S)."""
    mats = load_materials()
    rows = []
    for na in (1.335, 1.38):
        for metal in ("Au", "Ag", "Cu"):
            for buf in ("MgF2", "LiF", "CYTOP", "TeflonAF"):
                r = optimise([mats[buf].n, mats[metal].n], 0.0, na, na + 0.01, setting, objective="fwhm")
                rows.append(dict(setting=setting, n_sample=na, metal=metal, buffer=buf,
                                 **(r or dict(fwhm=np.nan))))
    return pd.DataFrame(rows)


def top_screen(setting: str) -> pd.DataFrame:
    """Max-FoM design per metal x top layer on MgF2, 1.38 -> 1.39 (BSA 5 nm, 2D monolayers)."""
    mats = load_materials()
    rows = []
    for metal in ("Ag", "Au"):
        for top in B8_FOM[metal]:
            if top == "none":
                nl, dt = [mats["MgF2"].n, mats[metal].n], 0.0
            else:
                t = mats[top]
                nl, dt = [mats["MgF2"].n, mats[metal].n, t.n], (5.0 if top == "BSA" else t.monolayer_nm)
            r = optimise(nl, dt, 1.38, 1.39, setting)
            rows.append(dict(setting=setting, metal=metal, top=top, FoM_B8=B8_FOM[metal][top],
                             **(r or dict(FoM=np.nan))))
    return pd.DataFrame(rows)


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    notes = []
    for setting in ("legacy", "project"):
        bs = buffer_screen(setting)
        bs.to_csv(TABLES / f"screen_buffer_{setting}.csv", index=False)
        ts = top_screen(setting)
        ts.to_csv(TABLES / f"screen_top_{setting}.csv", index=False)
        print(f"\n=== {setting} ===")
        print(bs[["n_sample", "metal", "buffer", "d_buffer", "d_metal", "fwhm", "R_min", "S"]].round(4).to_string())
        print(ts[["metal", "top", "FoM_B8", "FoM", "fwhm", "S", "R_min", "d_buffer", "d_metal"]].round(3).to_string())
        rho = {}
        for metal in ("Ag", "Au"):
            t = ts[ts.metal == metal]
            rho[metal] = spearmanr(t.FoM_B8, t.FoM.fillna(0)).statistic
        rho["all"] = spearmanr(ts.FoM_B8, ts.FoM.fillna(0)).statistic
        best = {}
        for na in (1.335, 1.38):
            b = bs[bs.n_sample == na]
            best[na] = {m: b[b.metal == m].sort_values("fwhm").buffer.iloc[0] for m in ("Au", "Ag", "Cu")}
        print("Spearman", rho, "best buffer", best)
        notes.append((setting, rho, best))
    return notes


if __name__ == "__main__":
    main()
