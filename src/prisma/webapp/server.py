"""PRISMA local web app: a FastAPI server around the design tool and the exact physics.

Run: ``python -m prisma.webapp`` (opens http://127.0.0.1:8000). Everything runs locally on the CPU; the
front end (static/) has no external dependencies, so the app works offline.

Endpoints
    GET  /api/meta       presets, materials, thickness bounds, training ranges
    POST /api/design     run the design tool (target or rules mode); designs + R(θ) curves + region data
    POST /api/explore    exact metrics and R(θ) of one design (the live physics playground)
    GET  /api/fom_map    best FoM per (material combination, preset) — the materials map
    GET  /api/results    accuracy, ablations, verification and published-design comparison (from results/tables)
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import threading
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..configs import all_configs, by_name
from ..materials import load_materials, load_samples
from ..metrics_np import measure_batch, reason_text, set_engine
from ..sampler import design_arrays
from ..settings import DATA, FIGURES, RESULTS, TABLES, physics
from ..tmm_np import critical_angle_deg, reflectance, stack

STATIC = Path(__file__).parent / "static"
N_PRISM = 1.51508
LOCK = threading.Lock()  # one design query at a time (TF model + worker processes)

LABELS = {
    "skin_basal": ("Skin cancer", "Basal cells", "Cancer"),
    "cervical_hela": ("Cervical cancer", "HeLa cells", "Cancer"),
    "blood_jurkat": ("Blood cancer", "Jurkat cells", "Cancer"),
    "adrenal_pc12": ("Adrenal gland cancer", "PC12 cells", "Cancer"),
    "breast_mda_mb_231": ("Breast cancer", "MDA-MB-231 cells", "Cancer"),
    "breast_mcf7": ("Breast cancer", "MCF-7 cells", "Cancer"),
    "malaria_ring": ("Malaria", "Ring stage", "Malaria"),
    "malaria_trophozoite": ("Malaria", "Trophozoite stage", "Malaria"),
    "malaria_schizont": ("Malaria", "Schizont stage", "Malaria"),
    "water_like_generic": ("Water-like sample", "Generic test case", "Reference"),
}

app = FastAPI(title="PRISMA: Plasmonic Resonance Inverse Sensor Modelling and Analysis")


# ----------------------------------------------------------------------------------------- helpers
def _f(x):
    """JSON-safe float (NaN/inf -> None)."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def _measure(cid: int, d, nh: float, nd: float) -> dict:
    nl, _ = design_arrays(np.array([cid]), 1, 1, 1)
    m = measure_batch(nl, np.asarray(d, float)[None], np.array([nh]), np.array([nd]))
    return {k: (v[0].item() if hasattr(v[0], "item") else v[0]) for k, v in m.items()}


def _curves(layers_n, d, nh: float, nd: float, m: dict, extra=None) -> dict:
    """R(θ) on a coarse full-range grid merged with fine grids around both dips (narrow LRSPR dips need it)."""
    tc_h = float(critical_angle_deg(nh, N_PRISM))
    tc_d = float(critical_angle_deg(nd, N_PRISM))
    lo = min(tc_h, tc_d) - 1.0
    grid = [np.arange(lo, 89.9, 0.02)]
    zoom = []
    for th, fw in ((m.get("theta_res"), m.get("fwhm")), (m.get("theta_res_d"), m.get("fwhm_d"))):
        if th is not None and np.isfinite(th):
            w = max(6 * fw, 0.15) if (fw is not None and np.isfinite(fw)) else 0.5
            grid.append(np.linspace(th - w, th + w, 700))
            zoom += [th - w, th + w]
    theta = np.unique(np.round(np.concatenate(grid), 6))
    theta = theta[(theta >= lo) & (theta <= 89.9)]
    out = dict(theta=theta.round(5).tolist(),
               healthy=reflectance(stack(N_PRISM, layers_n, nh), d, theta).round(6).tolist(),
               diseased=reflectance(stack(N_PRISM, layers_n, nd), d, theta).round(6).tolist(),
               theta_c=[tc_h, tc_d])
    if zoom:
        a, b = min(zoom), max(zoom)
        pad = 0.15 * (b - a)
        out["zoom"] = [max(a - pad, lo), min(b + pad, 89.9)]
    else:
        out["zoom"] = [max(lo, min(tc_h, tc_d) - 0.5), min(89.9, max(tc_h, tc_d) + 6)]
    for k, v in (extra or {}).items():
        out[k] = v
    return out


def _region(nh: float):
    """Dataset designs at a similar healthy index (±0.01): S vs FWHM per metal + lower envelope."""
    z = REGION
    if z is None:
        return None
    sel = np.abs(z["n_h"] - nh) <= 0.01
    rng = np.random.default_rng(0)
    out = {}
    for metal in ("Ag", "Au", "Cu"):
        s = sel & (z["metal"] == metal)
        S, F = z["S"][s], z["fwhm"][s]
        if not len(S):
            continue
        idx = rng.choice(len(S), min(900, len(S)), replace=False)
        bins = np.linspace(S.min(), S.max(), 26)
        env = []
        for a, b in zip(bins[:-1], bins[1:]):
            k = (S >= a) & (S < b)
            if k.any():
                env.append([float(0.5 * (a + b)), float(F[k].min())])
        out[metal] = dict(points=np.stack([S[idx], F[idx]], 1).round(5).tolist(), envelope=env, n=int(s.sum()))
    return out


def _load_region():
    p = DATA / "dataset.npz"
    if not p.exists():
        return None
    z = np.load(p)
    cfgs = all_configs()
    metal = np.array([cfgs[c].metal for c in z["cfg"]])
    return dict(n_h=z["n_h"], S=z["S"], fwhm=z["fwhm"], metal=metal)


REGION = _load_region()
JOBS = min(10, os.cpu_count() or 4)
set_engine("xla")  # exact metrics through the compiled TMM (same physics, faster)


def _warm_up():
    """Run one short design query in the background at start-up, so the first real query does not pay
    for loading TensorFlow and the network or for compiling the optics functions."""
    import shutil
    import tempfile

    tmp = tempfile.mkdtemp(prefix="prisma_warmup_")
    try:
        from ..design import parser, run
        with contextlib.redirect_stdout(io.StringIO()):
            run(parser().parse_args(["--preset", "adrenal_pc12", "--S", "57", "--fwhm", "0.05", "--steps", "2",
                                     "--no-plots", "--jobs", str(JOBS), "--out", tmp]))
            # rules mode as the Design tab sends it (S >= ..., R_min <= ...): compiles its gradient step
            run(parser().parse_args(["--preset", "adrenal_pc12", "--rule", "S>=55", "--rule", "Rmin<=0.1",
                                     "--objective", "min_fwhm", "--steps", "2", "--no-plots", "--jobs", str(JOBS),
                                     "--out", tmp]))
    except Exception:  # warm-up is only an optimisation
        pass
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


threading.Thread(target=_warm_up, daemon=True).start()


# ----------------------------------------------------------------------------------------- routes
@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/meta")
def meta():
    mats = load_materials()
    b = physics()["bounds_nm"]
    presets = []
    for k, s in load_samples().items():
        title, sub, group = LABELS.get(k, (k, "", "Other"))
        presets.append(dict(key=k, title=title, subtitle=sub, group=group, n_h=s.n_healthy, n_d=s.n_diseased))
    role = lambda r: [dict(name=m.name, n=_f(m.n.real), k=_f(m.n.imag), monolayer_nm=_f(m.monolayer_nm))
                      for m in mats.values() if m.role == r]
    return dict(presets=presets, buffers=role("buffer"), metals=role("metal"),
                tops=role("top") + role("top2d"), bounds=b, n_prism=N_PRISM, wavelength_nm=633.0,
                train=dict(n=[1.33, 1.42], dn=[0.002, 0.04]), n_configs=len(all_configs()))


class DesignReq(BaseModel):
    mode: str = "target"            # target | rules
    preset: str | None = None
    n_h: float
    n_d: float
    S: float | None = None
    fwhm: float | None = None
    rmin: float = 0.05
    s_min: float | None = None      # rules mode
    fwhm_max: float | None = None
    rmin_max: float | None = None
    objective: str = "min_fwhm"
    metals: list[str] | None = None
    buffers: list[str] | None = None
    tops: list[str] | None = None
    layers: list[int] | None = None
    steps: int = 100


@app.post("/api/design")
def design_query(q: DesignReq):
    from ..design import parser, run

    argv = ["--nh", repr(q.n_h), "--nd", repr(q.n_d), "--rmin", repr(q.rmin), "--steps", str(q.steps),
            "--jobs", str(JOBS), "--no-plots"]
    if q.preset:
        argv += ["--preset", q.preset]
    if q.mode == "rules":
        rules = []
        if q.s_min is not None:
            rules.append(f"S>={q.s_min}")
        if q.fwhm_max is not None:
            rules.append(f"FWHM<={q.fwhm_max}")
        rules.append(f"Rmin<={q.rmin_max if q.rmin_max is not None else 0.1}")
        for r in rules:
            argv += ["--rule", r]
        argv += ["--objective", q.objective]
    else:
        if q.S is None or q.fwhm is None:
            raise HTTPException(400, "target mode needs S and FWHM")
        argv += ["--S", repr(q.S), "--fwhm", repr(q.fwhm)]
    for flag, vals in (("--metals", q.metals), ("--buffers", q.buffers), ("--top", q.tops)):
        if vals:
            argv += [flag, ",".join(vals)]
    if q.layers:
        argv += ["--layers", ",".join(str(v) for v in q.layers)]
    out = RESULTS / "designs" / "ui" / datetime.now().strftime("%Y%m%d_%H%M%S")
    argv += ["--out", str(out)]
    if not LOCK.acquire(blocking=False):
        raise HTTPException(409, "another design query is still running")
    t0 = time.time()
    try:
        rep = run(parser().parse_args(argv))
    except SystemExit as e:
        raise HTTPException(400, str(e))
    finally:
        LOCK.release()
    designs = []
    for dsg in rep["designs"]:
        c = by_name(dsg["config"])
        th = dsg["thickness_nm"]
        d = np.array([th["buffer"], th["metal"], th["top"]], float)
        m = _measure(c.idx, d, q.n_h, q.n_d)
        nl, _ = design_arrays(np.array([c.idx]), 1, 1, 1)
        dsg["curves"] = _curves(nl[0], d, q.n_h, q.n_d, m)
        dsg["fwhm_diseased"] = _f(m["fwhm_d"])
        dsg["layers"] = _stack_layers(c, d)
        designs.append(dsg)
    rep = json.loads(json.dumps(rep, default=_f))
    rep["designs"] = json.loads(json.dumps(designs, default=_f))
    rep["region"] = _region(q.n_h)
    rep["seconds"] = round(time.time() - t0, 1)
    rep["output_dir"] = str(out.relative_to(RESULTS.parent))
    return rep


def _stack_layers(c, d):
    mats = load_materials()
    return [dict(role="prism", name="BK7", n=N_PRISM),
            dict(role="buffer", name=c.buffer, nm=_f(d[0]), n=_f(mats[c.buffer].n.real)),
            dict(role="metal", name=c.metal, nm=_f(d[1]), n=_f(mats[c.metal].n.real), k=_f(mats[c.metal].n.imag)),
            dict(role="top", name=c.top, nm=_f(d[2]), layers=c.layers if c.is_2d else None,
                 n=_f(mats[c.top].n.real))]


class ExploreReq(BaseModel):
    buffer: str = "MgF2"
    metal: str = "Ag"
    top: str = "BSA"
    layers: int = 1
    d_buffer: float = 1873.25
    d_metal: float = 15.0
    d_bsa: float = 2.0
    n_h: float = 1.381
    n_d: float = 1.395
    conventional: bool = False


@app.post("/api/explore")
def explore(q: ExploreReq):
    if not (1.0 <= q.n_h < N_PRISM - 0.01 and 1.0 <= q.n_d < N_PRISM - 0.01) or abs(q.n_d - q.n_h) < 1e-4:
        raise HTTPException(400, "sample indices must differ and lie below the prism index (1.515)")
    name = f"{q.buffer}/{q.metal}/{q.top}" + ("" if q.top == "BSA" else f"x{q.layers}")
    try:
        c = by_name(name)
    except KeyError:
        raise HTTPException(400, f"unknown configuration {name}")
    nl, d = design_arrays(np.array([c.idx]), q.d_buffer, q.d_metal, q.d_bsa)
    d = d[0]
    m = _measure(c.idx, d, q.n_h, q.n_d)
    res = _curves(nl[0], d, q.n_h, q.n_d, m)
    if q.conventional:  # same metal and top layer, no buffer, 50 nm metal: the classic Kretschmann sensor
        cn = np.array([load_materials()[c.metal].n, nl[0][2]])
        theta = np.array(res["theta"])
        res["conventional"] = reflectance(stack(N_PRISM, cn, q.n_h), np.array([50.0, d[2]]), theta).round(6).tolist()
    metrics = dict(theta_res=_f(m["theta_res"]), theta_res_d=_f(m["theta_res_d"]), R_min=_f(m["R_min"]),
                   R_min_d=_f(m["R_min_d"]), fwhm=_f(m["fwhm"]), fwhm_d=_f(m["fwhm_d"]), S=_f(m["S"]),
                   FoM=_f(m["FoM"]), theta_c=_f(m["theta_c"]), theta_c_d=_f(m["theta_c_d"]),
                   valid=bool(m["valid"]), reason=reason_text(int(m["reason"])))
    return dict(config=name, metrics=metrics, curves=res, layers=_stack_layers(c, d))


@app.get("/api/fom_map")
def fom_map():
    p = TABLES / "fom_map.csv"
    if not p.exists():
        raise HTTPException(404, "results/tables/fom_map.csv not found (run scripts/final_designs.py)")
    f = pd.read_csv(p)
    cells = []
    for r in f.itertuples():
        cells.append(dict(preset=r.preset, combo=f"{r.buffer}/{r.metal}/{r.top}", buffer=r.buffer, metal=r.metal,
                          top=r.top, config=r.config, ok=bool(r.ok), FoM=_f(r.FoM) if r.ok else None,
                          S=_f(r.S), fwhm=_f(r.fwhm), R_min=_f(r.R_min), d_buffer=_f(r.d_buffer),
                          d_metal=_f(r.d_metal), d_top=_f(r.d_top), n_h=_f(r.n_h), n_d=_f(r.n_d)))
    return dict(cells=cells, presets=list(dict.fromkeys(f.preset)))


def _published() -> dict:
    """Verification against published designs (scripts/verify_lrspr.py, scripts/compare_published.py)."""
    def csv(name):
        p = TABLES / name
        return pd.read_csv(p) if p.exists() else None

    out = {}
    r = csv("lrspr_reproduction.csv")
    if r is not None:
        rows = []
        for x in r.itertuples():
            same = getattr(x, "same_mode_k", float("nan"))
            rows.append(dict(kind=x.kind, n1=_f(x.n1), d1=int(x.d1_nm), d2=int(x.d2_nm),
                             S_paper=_f(x.S_paper), S=_f(x.S_prisma), F_paper=_f(x.FWHM_paper), F=_f(x.FWHM_prisma),
                             FoM_paper=_f(x.FoM_paper), FoM=_f(x.FoM_prisma), dFoM=_f(x.FoM_rel_diff_pct),
                             same_mode=None if pd.isna(same) else dict(k=_f(same), k_paper=_f(x.k_fwhm_paper),
                                                                        F=_f(x.same_mode_FWHM))))
        out["lrspr_repro"] = rows
    w = csv("lrspr_wark_checks.csv")
    if w is not None:
        claims = w[w.theta_res.isna()]
        out["wark_claims"] = [dict(claim=c.check, result=str(c.paper)) for c in claims.itertuples()]
    c = csv("lrspr_comparison.csv")
    if c is not None:
        c = c[c.prism == "BK7"]
        out["lrspr_cmp"] = [dict(source=x.source, structure=x.structure, query=x.query, S=_f(x.S), fwhm=_f(x.fwhm),
                                 FoM=_f(x.FoM), R_min=_f(x.R_min), R_min_d=_f(x.R_min_d), D_hi=_f(x.D_hi),
                                 yield_=_f(x.stable_yield)) for x in c.itertuples()]
    rp, tol, pc = csv("published_reproduction.csv"), csv("published_tolerance.csv"), csv("published_comparison.csv")
    if rp is not None and tol is not None and pc is not None:
        ang = rp[rp.quantity.isin(["theta_h", "theta_d"])].drop_duplicates(["sensor", "paper", "prisma_tmm"])
        S = rp[rp.quantity == "S"]
        rows = []
        for p in dict.fromkeys(pc.preset):
            pub = pc[(pc.preset == p) & (pc["query"] == "as published")].iloc[0]
            pr = pc[(pc.preset == p) & (pc["query"] == "R_min<=0.1, max_fom")].iloc[0]
            rows.append(dict(preset=p, sensor=pub.source, S_pub=_f(pub.S), FoM_pub=_f(pub.FoM_paper_rule),
                             S_prisma=_f(pr.S), FoM_prisma=_f(pr.FoM_paper_rule), y_pub=_f(pub.stable_yield),
                             y_prisma=_f(pr.stable_yield)))
        out["conventional"] = dict(n_angles=int(len(ang) + len(tol)),
                                   max_angle_diff=_f(max(ang["diff"].abs().max(), tol["diff"].abs().max())),
                                   max_S_rel_pct=_f(S.rel_diff_pct.abs().max()), rows=rows)
    return out


@app.get("/api/results")
def results():
    def csv(name):
        p = TABLES / name
        return pd.read_csv(p) if p.exists() else None

    out = {}
    t = csv("nn_test_nn_final_seed1_dipfix.csv")
    t0 = csv("nn_test_nn_final_seed1.csv")
    if t is not None:
        out["test"] = {r.method: dict(success=_f(r.success), valid=_f(r.valid), med_rel_dS=_f(r.med_rel_dS),
                                      med_rel_dFWHM=_f(r.med_rel_dFWHM), med_abs_dRmin=_f(r.med_abs_dRmin),
                                      sec=_f(r.sec_per_target), n=int(r.n)) for r in t.itertuples()}
    if t0 is not None:
        out["test_before_fix"] = {r.method: _f(r.success) for r in t0.itertuples()}
    out.update(_published())
    ab = csv("ablations.csv")
    if ab is not None:
        lab = {"full_short": "Full setup", "no_penalties": "Without penalties", "no_warm_start": "Without warm start",
               "no_theta_c_input": "Without θc input", "soft_variant": "Soft metric variant"}
        out["ablations"] = [dict(name=lab.get(r.ablation, r.ablation), success=_f(r.success),
                                 med_rel_dFWHM=_f(r.med_rel_dFWHM)) for r in ab.itertuples()]
    w = csv("benchmark_check.csv")
    if w is not None:
        out["benchmark"] = [dict(quantity=r.quantity, ours=_f(r.ours), published=_f(r.published)) for r in w.itertuples()]
    ds = csv("stress_designs.csv")
    sq = csv("stress_queries.csv")
    va = csv("validity_agreement.csv")
    it = csv("indep_test_sample.csv")
    ver = {}
    if it is not None:
        ver["test_sample"] = [int((it.success_claimed == it.success_indep).sum()), len(it)]
    if ds is not None:
        tm = ds[ds.success_indep.notna() & ~ds.id.str.startswith("M")]
        ver["claims"] = [int((tm.success_claimed == tm.success_indep).sum()), len(tm)]
    if sq is not None:
        de = sq[sq.de_configs_tried.fillna(0) > 0]
        ver["queries"] = len(sq)
        ver["de_missed"] = [int(de.de_found_success.sum()), len(de)]
    if va is not None:
        ver["validity"] = [int((va.tool_valid == va.indep_valid).sum()), len(va)]
    out["verification"] = ver
    data = DATA / "dataset_acceptance.csv"
    if data.exists():
        a = pd.read_csv(data)
        out["dataset"] = dict(simulated=int(a.attempts.sum()), valid=int(len(REGION["S"])) if REGION else None)
    return out


app.mount("/static", StaticFiles(directory=STATIC), name="static")
app.mount("/figures", StaticFiles(directory=FIGURES), name="figures")
