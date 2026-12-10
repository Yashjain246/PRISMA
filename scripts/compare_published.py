"""PRISMA vs the two published conventional-SPR sensors for the same cell types.

1. Rebuilds both published stacks with PRISMA's exact TMM and metrics and puts the recomputed numbers
   next to the values printed in the papers (reproduction check).
2. Repeats the papers' own tolerance test (all layers +5 % / -5 % at once -> resonance angles).
3. Runs the PRISMA design tool on the same six presets (rules mode, R_min <= 0.1; objectives max_fom
   and max_s) and re-measures the top design of each run.
4. Compares like with like: S, FWHM (healthy and diseased), FoM under each paper's own definition and
   under PRISMA's, DA, and the +-5 % fabrication yield of every design (same perturbations for all).

Outputs
    results/tables/published_reproduction.csv   paper value vs PRISMA recomputation
    results/tables/published_tolerance.csv      the papers' +-5 % all-layer test, recomputed
    results/tables/published_comparison.csv     published designs and PRISMA designs, same metrics
    results/figures/published_vs_prisma.png     S and FoM per cell type
    results/figures/published_curves.png        R(theta) of a published design vs a PRISMA design
    results/published_comparison/designs/       design-tool outputs (reused unless --rerun-designs)

Usage: python scripts/compare_published.py [--rerun-designs]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from prisma.configs import by_name, mono_table
from prisma.materials import load_samples
from prisma.metrics_np import measure_batch, reason_text
from prisma.sampler import design_arrays
from prisma.settings import RESULTS
from prisma.tmm_np import reflectance, stack

N_PRISM = 1.51508
AG = 0.056206 + 4.2776j  # the papers' silver index (same as PRISMA's 0.0562 + 4.2776i)

# name, complex index, thickness (nm), perturbed in the yield test (2D monolayers are not)
PUBLISHED = {
    "malaria": dict(
        label="Published malaria sensor", structure="BK7/Ag/Si/TiO2",
        layers=[("Ag", AG, 55.0, True), ("Si", 3.91560 + 0.019589j, 1.5, True), ("TiO2", 2.5836 + 0j, 1.0, True)],
        presets=["malaria_ring", "malaria_trophozoite", "malaria_schizont"],
        fom_rule="avg"),  # FoM = S / mean(FWHM healthy, FWHM diseased)
    "cancer": dict(
        label="Published cancer sensor", structure="BK7/MgO/Ag/HfO2/WS2",
        layers=[("MgO", 1.7346 + 0j, 5.0, True), ("Ag", AG, 50.0, True), ("HfO2", 1.8943 + 0j, 7.0, True),
                ("WS2", 4.9 + 0.3124j, 0.80, False)],
        presets=["blood_jurkat", "cervical_hela", "skin_basal"],
        fom_rule="diseased"),  # FoM = S / FWHM diseased
}

# values printed in the papers' result tables (angles there are rounded to 0.1 deg)
REPORTED = {
    "malaria_ring": dict(theta_h=87.6, theta_d=82.5, S=425.0, fwhm_h=4.186, fwhm_d=2.631, FoM=124.70),
    "malaria_trophozoite": dict(theta_h=87.6, theta_d=78.5, S=337.03, fwhm_h=4.186, fwhm_d=1.996, FoM=109.03),
    "malaria_schizont": dict(theta_h=87.6, theta_d=76.4, S=302.70, fwhm_h=4.186, fwhm_d=1.753, FoM=101.95),
    "blood_jurkat": dict(theta_h=81.2, theta_d=86.3, S=364.28, fwhm_h=3.73, fwhm_d=4.87, FoM=74.77),
    "cervical_hela": dict(theta_h=79.2, theta_d=86.9, S=320.83, fwhm_h=3.32, fwhm_d=5.11, FoM=62.78),
    "skin_basal": dict(theta_h=77.5, theta_d=82.4, S=245.0, fwhm_h=3.00, fwhm_d=3.99, FoM=61.44),
}
# the papers' tolerance tables: resonance angle (deg) with every layer scaled by the factor
TOL_REPORTED = {
    "malaria": {1.05: {1.396: 83.1, 1.381: 78.8, 1.371: 76.6}, 1.00: {1.396: 82.5, 1.381: 78.5, 1.371: 76.4},
                0.95: {1.396: 82.0, 1.381: 78.1, 1.371: 76.1}},
    "cancer": {1.05: {1.376: 82.1, 1.390: 86.9, 1.368: 79.8, 1.392: 86.9, 1.360: 78.0, 1.380: 83.4},
               1.00: {1.376: 81.2, 1.390: 86.3, 1.368: 79.2, 1.392: 86.9, 1.360: 77.5, 1.380: 82.4},
               0.95: {1.376: 80.5, 1.390: 85.0, 1.368: 78.6, 1.392: 85.9, 1.360: 76.9, 1.380: 81.6}},
}

N_MC, FRAC, SEED = 200, 0.05, 0  # same +-5 % Monte Carlo as the design tool
REL_TOL = dict(S=0.03, fwhm=0.10, R_min=0.05)  # PRISMA's success tolerances


def fom_variants(m: dict) -> dict:
    S, fh, fd = m["S"], m["fwhm"], m["fwhm_d"]
    with np.errstate(divide="ignore", invalid="ignore"):
        return dict(FoM_healthy=S / fh, FoM_avg=S / (0.5 * (fh + fd)), FoM_diseased=S / fd,
                    FoM_worst=S / np.maximum(fh, fd))


def paper_fom(row: dict, rule: str) -> float:
    return row["FoM_avg"] if rule == "avg" else row["FoM_diseased"]


def stability(layers_n: np.ndarray, d_samples: np.ndarray, nh: float, nd: float, nominal: dict,
              n_prism: float = N_PRISM) -> dict:
    """Metrics of the perturbed copies and two yields.

    stable_yield: the fabricated sensor still performs like the nominal one: dip found, S within 3 %,
    FWHM within 10 %, R_min within 0.05 of the nominal values (same tolerances as PRISMA's success test).
    rule_yield:   additionally passes PRISMA's design rules (valid dip, R_min <= 0.1, theta_res < 85 deg).
    """
    n = len(d_samples)
    m = measure_batch(np.broadcast_to(layers_n, (n, layers_n.shape[-1])), d_samples, nh, nd, n_prism)
    with np.errstate(invalid="ignore", divide="ignore"):
        close = ((np.abs(m["S"] - nominal["S"]) <= REL_TOL["S"] * abs(nominal["S"]))
                 & (np.abs(m["fwhm"] - nominal["fwhm"]) <= REL_TOL["fwhm"] * nominal["fwhm"])
                 & (np.abs(m["R_min"] - nominal["R_min"]) <= REL_TOL["R_min"]))
    found = np.isfinite(m["S"]) & np.isfinite(m["fwhm"])
    stable = found & close
    rule_ok = stable & m["valid"] & (m["R_min"] <= 0.1)
    sd = lambda x: float(np.nanstd(np.where(found, x, np.nan)))
    return dict(stable_yield=float(stable.mean()), rule_yield=float(rule_ok.mean()),
                theta_res_std=sd(m["theta_res"]), fwhm_std=sd(m["fwhm"]), S_std=sd(m["S"]))


def perturb(d: np.ndarray, mask: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    f = 1 + rng.uniform(-FRAC, FRAC, (N_MC, len(d)))
    f[:, ~mask] = 1.0
    return d[None, :] * f


def published_arrays(key):
    L = PUBLISHED[key]["layers"]
    return (np.array([n for _, n, _, _ in L], np.complex128), np.array([t for _, _, t, _ in L], float),
            np.array([p for _, _, _, p in L], bool))


def measure_one(layers_n, d, nh, nd) -> dict:
    m = measure_batch(layers_n[None], d[None], nh, nd, N_PRISM)
    row = {k: (v[0].item() if hasattr(v[0], "item") else v[0]) for k, v in m.items()}
    row.update({k: float(v[0]) for k, v in fom_variants(m).items()})
    row["rule_check"] = reason_text(int(row["reason"]))
    return row


# --------------------------------------------------------------------------- 1 + 2: published designs
def reproduce():
    samples = load_samples()
    rows, comp = [], []
    for key, P in PUBLISHED.items():
        nl, d, mask = published_arrays(key)
        for p in P["presets"]:
            s = samples[p]
            row = measure_one(nl, d, s.n_healthy, s.n_diseased)
            rep = REPORTED[p]
            # the papers compute S from angles rounded to 0.1 deg; do the same with our angles
            S_round = (round(row["theta_res_d"], 1) - round(row["theta_res"], 1)) / (s.n_diseased - s.n_healthy)
            mine = dict(theta_h=row["theta_res"], theta_d=row["theta_res_d"], S=row["S"], fwhm_h=row["fwhm"],
                        fwhm_d=row["fwhm_d"], FoM=paper_fom(row, P["fom_rule"]))
            for q, v in rep.items():
                rows.append(dict(sensor=P["label"], preset=p, quantity=q, paper=v, prisma_tmm=mine[q],
                                 diff=mine[q] - v, rel_diff_pct=100 * (mine[q] - v) / v))
            rows.append(dict(sensor=P["label"], preset=p, quantity="S_from_0.1deg_rounded_angles", paper=rep["S"],
                             prisma_tmm=S_round, diff=S_round - rep["S"], rel_diff_pct=100 * (S_round - rep["S"]) / rep["S"]))
            st = stability(nl, perturb(d, mask), s.n_healthy, s.n_diseased,
                           dict(S=row["S"], fwhm=row["fwhm"], R_min=row["R_min"]))
            comp.append(dict(preset=p, source=P["label"], query="as published", structure=P["structure"],
                             thickness_nm="/".join(f"{t:g}" for t in d), **pick(row), fom_rule=P["fom_rule"],
                             FoM_paper_rule=paper_fom(row, P["fom_rule"]), tool_yield=np.nan, **st))
    tol = []
    for key, table in TOL_REPORTED.items():
        nl, d, _ = published_arrays(key)
        for f, by_n in table.items():
            for n_s, th_paper in by_n.items():
                lo = float(np.degrees(np.arcsin(n_s / N_PRISM)))
                m = measure_batch(nl[None], (d * f)[None], n_s, n_s + 1e-3, N_PRISM)
                tol.append(dict(sensor=PUBLISHED[key]["label"], thickness_factor=f, n_sample=n_s,
                                theta_paper=th_paper, theta_prisma_tmm=float(m["theta_res"][0]),
                                diff=float(m["theta_res"][0]) - th_paper, theta_c=lo))
    return pd.DataFrame(rows), pd.DataFrame(tol), comp


def pick(row):
    keys = ["theta_res", "theta_res_d", "S", "fwhm", "fwhm_d", "R_min", "R_min_d", "FoM_healthy", "FoM_avg",
            "FoM_diseased", "FoM_worst", "DA", "valid", "rule_check"]
    return {k: row[k] for k in keys}


# --------------------------------------------------------------------------- 3: PRISMA designs
def prisma_designs(rerun: bool):
    from prisma.design import parser, run

    samples = load_samples()
    base = RESULTS / "published_comparison" / "designs"
    comp = []
    for key, P in PUBLISHED.items():
        for p in P["presets"]:
            s = samples[p]
            for obj in ("max_fom", "max_s"):
                out = base / f"{p}_{obj}"
                f = out / "designs.json"
                if rerun or not f.exists():
                    run(parser().parse_args(["--preset", p, "--rule", "Rmin<=0.1", "--objective", obj,
                                             "--no-plots", "--out", str(out)]))
                rep = json.loads(f.read_text(encoding="utf-8"))
                top = rep["designs"][0]
                c = by_name(top["config"])
                t = top["thickness_nm"]
                d3 = np.array([t["buffer"], t["metal"], t["top"]], float)
                nl, dd = design_arrays(np.array([c.idx]), d3[0], d3[1], d3[2])
                row = measure_one(nl[0], dd[0], s.n_healthy, s.n_diseased)
                mask = np.array([True, True, mono_table()[c.idx] == 0])
                samp = perturb(d3, mask)
                _, ds = design_arrays(np.full(N_MC, c.idx), samp[:, 0], samp[:, 1], samp[:, 2])
                st = stability(nl[0], ds, s.n_healthy, s.n_diseased,
                               dict(S=row["S"], fwhm=row["fwhm"], R_min=row["R_min"]))
                comp.append(dict(preset=p, source="PRISMA", query=f"R_min<=0.1, {obj}", structure=f"BK7/{c.name}",
                                 thickness_nm=f"{t['buffer']:g}/{t['metal']:g}/{t['top']:g}", **pick(row),
                                 fom_rule=P["fom_rule"], FoM_paper_rule=paper_fom(row, P["fom_rule"]),
                                 tool_yield=top["robustness_pm5pct"]["yield_"], **st))
    return comp


# --------------------------------------------------------------------------- figures
LABEL = {"malaria_ring": "Malaria\nring", "malaria_trophozoite": "Malaria\ntrophozoite",
         "malaria_schizont": "Malaria\nschizont", "blood_jurkat": "Jurkat\n(blood)",
         "cervical_hela": "HeLa\n(cervical)", "skin_basal": "Basal\n(skin)"}


def figures(df: pd.DataFrame):
    from prisma.plotting import INK2, SERIES, plt, save, setup

    setup()
    presets = list(LABEL)
    groups = [("as published", "Published design", SERIES[0]),
              ("R_min<=0.1, max_fom", "PRISMA, best FoM", SERIES[1]),
              ("R_min<=0.1, max_s", "PRISMA, highest S", SERIES[2])]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    x = np.arange(len(presets))
    w = 0.26
    for ax, col, ylab, log in [(axes[0], "S", "Sensitivity S (deg/RIU)", False),
                               (axes[1], "FoM_paper_rule", "FoM (1/RIU), each paper's own definition", True)]:
        for k, (q, lab, c) in enumerate(groups):
            v = [df[(df.preset == p) & (df["query"] == q)][col].iloc[0] for p in presets]
            ax.bar(x + (k - 1) * w, v, w - 0.03, color=c, label=lab, zorder=2)
        ax.set_xticks(x, [LABEL[p] for p in presets], fontsize=7.5)
        ax.set_ylabel(ylab)
        if log:
            ax.set_yscale("log")
    axes[0].set_title("Sensitivity: the published designs are higher")
    axes[1].set_title("Figure of merit: PRISMA designs are higher")
    axes[0].legend(loc="upper right")
    fig.text(0.5, -0.04, "FoM = S / FWHM. Malaria paper: mean of healthy and diseased FWHM; cancer paper: diseased "
             "FWHM. PRISMA designs scored with the same rule. All values recomputed with PRISMA's exact TMM.",
             ha="center", fontsize=7.5, color=INK2)
    save(fig, RESULTS / "figures" / "published_vs_prisma.png")

    # R(theta): published vs PRISMA best-FoM design, one panel per paper
    samples = load_samples()
    th = np.arange(60.0, 89.9, 0.0005)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, (key, p) in zip(axes, [("malaria", "malaria_ring"), ("cancer", "blood_jurkat")]):
        s = samples[p]
        nl, d, _ = published_arrays(key)
        pr = df[(df.preset == p) & (df["query"] == "R_min<=0.1, max_fom")].iloc[0]
        c = by_name(pr.structure.split("/", 1)[1])
        tb, tm, tt = (float(v) for v in pr.thickness_nm.split("/"))
        nl2, d2 = design_arrays(np.array([c.idx]), tb, tm, tt)
        for lab, L, D, col in [(PUBLISHED[key]["structure"] + " (published)", nl, d, SERIES[0]),
                               (pr.structure + " (PRISMA)", nl2[0], d2[0], SERIES[1])]:
            for n_s, ls, tag in [(s.n_healthy, "-", "healthy"), (s.n_diseased, "--", "diseased")]:
                R = reflectance(stack(N_PRISM, L, n_s), D, th)
                ax.plot(th, R, ls, color=col, lw=1.4, label=f"{lab}, {tag} n = {n_s}")
        ax.set_xlabel("Incidence angle (deg)")
        ax.set_title(LABEL[p].replace("\n", " "))
        ax.legend(loc="lower left", fontsize=6.5)
    axes[0].set_ylabel("Reflectance R_p")
    save(fig, RESULTS / "figures" / "published_curves.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rerun-designs", action="store_true")
    args = ap.parse_args()
    repro, tol, comp_pub = reproduce()
    comp = pd.DataFrame(comp_pub + prisma_designs(args.rerun_designs))
    tables = RESULTS / "tables"
    repro.to_csv(tables / "published_reproduction.csv", index=False)
    tol.to_csv(tables / "published_tolerance.csv", index=False)
    comp.to_csv(tables / "published_comparison.csv", index=False)
    figures(comp)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(repro.round(4).to_string(index=False))
    print(tol.round(3).to_string(index=False))
    print(comp.drop(columns=["rule_check"]).round(4).to_string(index=False))
    print(comp[["preset", "query", "rule_check"]].to_string(index=False))


if __name__ == "__main__":
    main()
