"""Verification against published long-range SPR (LRSPR) designs, and a like-for-like comparison.

A. Published LRSPR study (Sensors 2018, 18, 2757; open access): glass n0 = 1.52 / cavity (n1, d1) /
   Au 0.18344 + 3.4332i (d2) / sample n3, 633 nm, p-polarised. Its Table 1 lists 23 structures
   (Kretschmann, LRSPR by evanescent coupling, LRSPR through cavity modes). Their definitions, used here:
     * dip position as k = n0 sin(theta); dynamic range D = range of n3 in [1.34, 1.45] where the
       dip reflectance is below 0.25;
     * S = (k at upper D limit - k at lower D limit) / (D upper - D lower);
     * FWHM (in k) at the deepest dip (|r_p|^2 = 0 condition), width at the 0.5 reflectance level;
     * FoM = S / FWHM (a ratio of two k-quantities, so it equals the angular S/FWHM, in 1/RIU).
   Every row is recomputed with PRISMA's TMM and compared with the printed value.
B. Further claims of the published LRSPR experiment already used as the regression benchmark
   (SF10 / CYTOP / Cr / Au / water at 814 nm): FWHM vs gold thickness, LRSP present up to 60 nm Au,
   narrower dip for 1500 nm CYTOP / 24 nm Au.
C. Like-for-like design comparison for a water-like sample (n 1.340 -> 1.350): the best published
   structures re-measured with PRISMA's exact metrics vs PRISMA design-tool answers (rules mode,
   R_min <= 0.1, objective max_fom), all with the same +-5 % fabrication-yield test and dynamic range.

Outputs: results/tables/lrspr_reproduction.csv, lrspr_wark_checks.csv, lrspr_comparison.csv,
results/figures/lrspr_comparison.png, results/lrspr_comparison/designs/ (design-tool runs; reused
unless --rerun-designs).
Usage: python scripts/verify_lrspr.py [--rerun-designs]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_published import measure_one, perturb, stability  # noqa: E402  (also puts src/ on the path)

import numpy as np
import pandas as pd

from prisma.configs import by_name, mono_table
from prisma.materials import index
from prisma.sampler import design_arrays
from prisma.settings import RESULTS
from prisma.tmm_np import reflectance, stack

AU_PAPER = 0.18344 + 3.4332j
N0_PAPER = 1.52
N3 = np.round(np.arange(1.34, 1.45 + 1e-9, 1e-4), 4)
# Table 1 of the published study: (n1, d1, d2) -> (D low, D high, k low, k high, S, FWHM, k at FWHM, FoM)
TABLE1 = [
    ("Kretschmann", 1.5200, 0, 48, 1.3400, 1.3983, 1.4510, 1.5137, 1.0757, 0.0469, 1.3400, 22.9344),
    ("evanescent", 1.3400, 930, 20, 1.3400, 1.3660, 1.3538, 1.3697, 0.6127, 0.0022, 1.3400, 273.6243),
    ("evanescent", 1.3400, 660, 30, 1.3400, 1.3885, 1.3685, 1.3960, 0.5680, 0.0056, 1.3400, 101.8497),
    ("evanescent", 1.3400, 510, 40, 1.3400, 1.4191, 1.3849, 1.4247, 0.5030, 0.0108, 1.3400, 46.4032),
    ("evanescent", 1.3400, 420, 50, 1.3400, 1.4485, 1.4010, 1.4485, 0.4380, 0.0176, 1.3400, 24.9548),
    ("evanescent", 1.3400, 360, 60, 1.3400, 1.4500, 1.4155, 1.4516, 0.3276, 0.0254, 1.3400, 12.9010),
    ("evanescent", 1.3400, 310, 70, 1.3400, 1.4500, 1.4284, 1.4573, 0.2621, 0.0371, 1.3400, 7.0632),
    ("cavity mode", 1.3616, 500, 20, 1.3955, 1.4157, 1.3971, 1.4151, 0.8927, 0.0165, 1.4092, 54.1772),
    ("cavity mode", 1.3616, 1000, 20, 1.3400, 1.3778, 1.3655, 1.3858, 0.5374, 0.0024, 1.3709, 223.4523),
    ("cavity mode", 1.3616, 1500, 20, 1.3400, 1.3404, 1.3665, 1.3667, 0.4198, 0.0011, 1.3665, 373.7145),
    ("cavity mode", 1.3616, 500, 30, 1.3400, 1.4439, 1.3783, 1.4439, 0.6315, 0.0072, 1.4207, 87.5131),
    ("cavity mode", 1.3900, 500, 20, 1.4218, 1.4477, 1.4249, 1.4474, 0.8673, 0.0122, 1.4412, 71.0818),
    ("cavity mode", 1.3900, 1000, 20, 1.3400, 1.4029, 1.3829, 1.4133, 0.4836, 0.0026, 1.3984, 182.3115),
    ("cavity mode", 1.3900, 1500, 20, 1.3400, 1.3652, 1.3860, 1.3947, 0.3456, 0.0026, 1.3872, 132.2752),
    ("cavity mode", 1.3900, 2000, 20, 1.3400, 1.3512, 1.3873, 1.3901, 0.2490, 0.0018, 1.3873, 138.0813),
    ("cavity mode", 1.3900, 2500, 20, 1.3400, 1.3454, 1.3881, 1.3891, 0.1840, 0.0012, 1.3881, 154.6768),
    ("cavity mode", 1.3900, 3000, 20, 1.3400, 1.3425, 1.3885, 1.3889, 0.1391, 0.0008, 1.3885, 170.0563),
    ("cavity mode", 1.3900, 3500, 20, 1.3400, 1.3408, 1.3888, 1.3889, 0.1073, 0.0006, 1.3888, 185.0506),
    ("cavity mode", 1.3900, 4000, 20, 1.3400, 1.3397, 1.3890, 1.3890, 0.0840, 0.0004, 1.3890, 199.8070),
    ("cavity mode", 1.3900, 500, 30, 1.3400, 1.4500, 1.3921, 1.4570, 0.5903, 0.0077, 1.4479, 76.5967),
    ("cavity mode", 1.3900, 1000, 30, 1.3400, 1.3477, 1.3960, 1.4001, 0.5388, 0.0042, 1.3960, 127.6527),
    ("cavity mode", 1.3900, 500, 40, 1.3400, 1.4500, 1.4093, 1.4726, 0.5754, 0.0137, 1.4170, 42.0868),
    ("cavity mode", 1.3900, 500, 48, 1.3400, 1.4067, 1.4214, 1.4655, 0.6605, 0.0138, 1.4214, 48.0453),
]
COLS = ["D_lo", "D_hi", "k_lo", "k_hi", "S", "FWHM", "k_fwhm", "FoM"]


def paper_stack(n1, d1, d2):
    """Internal layers [cavity, Au] (the Kretschmann row has no cavity: d1 = 0 with n1 = n0)."""
    return np.array([n1, AU_PAPER], np.complex128), np.array([float(d1), float(d2)])


# --------------------------------------------------------------------------- k-space dip analysis
def dips_vs_n3(nl, d, n0, n3, k_step=5e-5):
    """Deepest dip of R(k) for k in (n3, n0) for every sample index: (k_res, R_min, found)."""
    k = np.arange(1.30, n0, k_step)
    th = np.degrees(np.arcsin(k / n0))
    nfull = np.concatenate([np.full((len(n3), 1), n0, complex), np.broadcast_to(nl, (len(n3), len(nl))),
                            n3[:, None].astype(complex)], 1)
    R = reflectance(nfull, d[None, :], th[None, :])
    R = np.where(k[None, :] > n3[:, None] + 1e-6, R, np.inf)
    i = np.argmin(R, 1)
    # a dip whose minimum has reached the sample's critical edge still counts (the published table does
    # the same: at several upper dynamic-range limits the dip position equals n3)
    found = (i > 0) & (i < len(k) - 1)
    # zoom: +-2 coarse steps, 401 points
    kz = k[i][:, None] + np.linspace(-2 * k_step, 2 * k_step, 401)[None, :]
    kz = np.clip(kz, n3[:, None] + 1e-7, n0 - 1e-7)
    Rz = reflectance(nfull, d[None, :], np.degrees(np.arcsin(kz / n0)))
    j = np.argmin(Rz, 1)
    r = np.arange(len(n3))
    return kz[r, j], Rz[r, j], found


def fwhm_k(nl, d, n0, n3, k_res, level=0.5, half=0.05, pts=200001):
    """Width of the dip in k at an absolute reflectance level (0.5 = the published definition)."""
    # the curve is continuous through the critical edge, so the left crossing may lie below k = n3
    k = np.linspace(max(k_res - half, 1.30), min(k_res + half, n0 - 1e-7), pts)
    R = reflectance(stack(n0, nl, n3), d, np.degrees(np.arcsin(k / n0)))
    i = int(np.argmin(R))
    if R[i] >= level:
        return np.nan
    left = np.nonzero(R[:i] >= level)[0]
    right = np.nonzero(R[i:] >= level)[0]
    if not len(left) or not len(right):
        return np.nan
    a, b = left[-1], i + right[0]
    xl = k[a] + (level - R[a]) * (k[a + 1] - k[a]) / (R[a + 1] - R[a])
    xr = k[b - 1] + (level - R[b - 1]) * (k[b] - k[b - 1]) / (R[b] - R[b - 1])
    return xr - xl


def nearest_dip(nl, d, n0, n3, k_target, span=0.01, step=2e-6):
    """The local reflectance minimum closest to ``k_target`` (k, R, FWHM in k) at sample index n3."""
    k = np.arange(k_target - span, min(k_target + span, n0 - 1e-6), step)
    R = reflectance(stack(n0, nl, n3), d, np.degrees(np.arcsin(k / n0)))
    loc = np.nonzero((R[1:-1] < R[:-2]) & (R[1:-1] < R[2:]))[0] + 1
    j = loc[np.argmin(np.abs(k[loc] - k_target))]
    return k[j], R[j], fwhm_k(nl, d, n0, n3, k[j], half=0.0015, pts=30001)


def k_metrics(nl, d, n0=N0_PAPER, fwhm_n3=None):
    """The published study's metrics for one structure (dynamic range block containing the deepest dip).

    FWHM is taken at the deepest dip, or at sample index ``fwhm_n3`` when given (the table's Kretschmann
    and evanescent-coupling rows state 1.3400 there)."""
    kr, Rm, found = dips_vs_n3(nl, d, n0, N3)
    ok = found & (Rm < 0.25)
    if not ok.any():
        return dict(D_lo=np.nan, D_hi=np.nan, k_lo=np.nan, k_hi=np.nan, S=np.nan, FWHM=np.nan, k_fwhm=np.nan,
                    FoM=np.nan, R_min_best=np.nan)
    best = int(np.nanargmin(np.where(ok, Rm, np.inf)))
    lo = best
    while lo > 0 and ok[lo - 1]:
        lo -= 1
    hi = best
    while hi < len(N3) - 1 and ok[hi + 1]:
        hi += 1
    S = (kr[hi] - kr[lo]) / (N3[hi] - N3[lo]) if hi > lo else np.nan
    if fwhm_n3 is not None:
        best = int(np.argmin(np.abs(N3 - fwhm_n3)))
    F = fwhm_k(nl, d, n0, N3[best], kr[best])
    return dict(D_lo=N3[lo], D_hi=N3[hi], k_lo=kr[lo], k_hi=kr[hi], S=S, FWHM=F, k_fwhm=kr[best],
                FoM=S / F, R_min_best=Rm[best], n3_best=N3[best])


def part_a():
    rows = []
    for kind, n1, d1, d2, *paper in TABLE1:
        nl, d = paper_stack(n1, d1, d2)
        m = k_metrics(nl, d, fwhm_n3=1.34 if kind != "cavity mode" else None)
        row = dict(kind=kind, n1=n1, d1_nm=d1, d2_nm=d2)
        for c, p in zip(COLS, paper):
            row[f"{c}_paper"] = p
            row[f"{c}_prisma"] = m[c]
        row["FoM_rel_diff_pct"] = 100 * (m["FoM"] - paper[-1]) / paper[-1]
        row["S_rel_diff_pct"] = 100 * (m["S"] - paper[4]) / paper[4]
        row["FWHM_diff"] = m["FWHM"] - paper[5]
        row["R_min_at_best"] = m["R_min_best"]
        row["n3_at_best"] = m.get("n3_best", np.nan)
        # thick cavities support many cavity modes; the table follows the dip on the long-range plasmon
        # line (k ~ 1.389), which is not the deepest one. Measure that same dip at n3 = 1.34.
        if d1 >= 3500:
            kk, rr, ff = nearest_dip(nl, d, N0_PAPER, 1.34, paper[6])
            row.update(same_mode_k=kk, same_mode_R=rr, same_mode_FWHM=ff)
        rows.append(row)
        print(f"{kind:12s} {n1:.4f} {d1:5d} {d2:3d}  D {m['D_lo']:.4f}-{m['D_hi']:.4f} ({paper[0]:.4f}-{paper[1]:.4f})"
              f"  S {m['S']:.4f} ({paper[4]})  FWHM {m['FWHM']:.5f} ({paper[5]})  FoM {m['FoM']:.2f} ({paper[7]})",
              flush=True)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- B: benchmark experiment
def part_b():
    from prisma.benchmark import lrspr_stack, main_dip

    rows = []
    fw = {}
    for au in range(10, 61, 5):
        th, R, F = main_dip(*lrspr_stack(au))
        fw[au] = F
        rows.append(dict(check=f"Au {au} nm, CYTOP 1180 nm", theta_res=th, R_min=R, fwhm_deg=F, paper=""))
    plateau = [fw[a] for a in (10, 15, 20, 25)]
    th, R, F = main_dip(*lrspr_stack(24.0, 1500.0))
    rows.append(dict(check="Au 24 nm, CYTOP 1500 nm", theta_res=th, R_min=R, fwhm_deg=F,
                     paper="predicted narrower than 1180/32"))
    th32, R32, F32 = main_dip(*lrspr_stack(32.0, 1180.0))
    summary = [
        dict(claim="FWHM decreases as the gold gets thinner (60 -> 30 nm)",
             result=bool(all(fw[a] > fw[b] for a, b in zip((60, 55, 50, 45, 40, 35), (55, 50, 45, 40, 35, 30))))),
        dict(claim="FWHM levels off at about 0.13 deg below 30 nm",
             result=f"{min(plateau):.3f}-{max(plateau):.3f} deg for 10-25 nm Au"),
        dict(claim="an LRSP dip exists for every gold thickness up to 60 nm",
             result=bool(all(np.isfinite(fw[a]) for a in fw))),
        dict(claim="1500 nm CYTOP / 24 nm Au gives a narrower dip than 1180 nm / 32 nm",
             result=f"{F:.4f} vs {F32:.4f} deg ({'yes' if F < F32 else 'no'})"),
    ]
    return pd.DataFrame(rows), pd.DataFrame(summary)


# --------------------------------------------------------------------------- C: like-for-like
NH, ND = 1.340, 1.350
BK7 = float(index("BK7").real)
PICK = [("evanescent", 1.34, 930, 20), ("cavity mode", 1.3616, 1000, 20), ("cavity mode", 1.39, 1000, 20),
        ("Kretschmann", 1.52, 0, 48)]


def yield_of(nl, d, mask, n0=BK7):
    m0 = measure_batch_n0(nl, d, n0)
    samp = perturb(d, mask)
    return stability(nl, samp, NH, ND, dict(S=m0["S"], fwhm=m0["fwhm"], R_min=m0["R_min"]), n_prism=n0)


def measure_batch_n0(nl, d, n0):
    from prisma.metrics_np import measure_batch
    m = measure_batch(nl[None], d[None], NH, ND, n0)
    return {k: (v[0].item() if hasattr(v[0], "item") else v[0]) for k, v in m.items()}


def part_c(rerun):
    from prisma.design import parser, run
    from prisma.metrics_np import reason_text

    rows = []
    for kind, n1, d1, d2 in PICK:
        nl, d = paper_stack(n1, d1, d2)
        for n0, tag in [(N0_PAPER, "glass 1.52"), (BK7, "BK7")]:
            m = measure_batch_n0(nl, d, n0)
            km = k_metrics(nl, d, n0)
            st = yield_of(nl, d, np.array([d1 > 0, True]), n0)
            rows.append(dict(source="published", structure=f"{'cavity n=%.4f %d nm/' % (n1, d1) if d1 else ''}Au {d2} nm",
                             prism=tag, query=kind, theta_res=m["theta_res"], S=m["S"], fwhm=m["fwhm"],
                             fwhm_d=m["fwhm_d"], R_min=m["R_min"], R_min_d=m["R_min_d"], FoM=m["FoM"],
                             valid=bool(m["valid"]), rule_check=reason_text(int(m["reason"])),
                             D_lo=km["D_lo"], D_hi=km["D_hi"], tool_yield=np.nan, **st))
    base = RESULTS / "lrspr_comparison" / "designs"
    queries = [("Au only", ["--metals", "Au"]), ("any material", [])]
    for label, extra in queries:
        out = base / ("au_only" if extra else "any")
        f = out / "designs.json"
        if rerun or not f.exists():
            run(parser().parse_args(["--nh", str(NH), "--nd", str(ND), "--rule", "Rmin<=0.1", "--objective",
                                     "max_fom", "--no-plots", "--out", str(out), *extra]))
        rep = json.loads(f.read_text(encoding="utf-8"))
        for top in rep["designs"][:3]:
            c = by_name(top["config"])
            t = top["thickness_nm"]
            nl, dd = design_arrays(np.array([c.idx]), t["buffer"], t["metal"], t["top"])
            m = measure_batch_n0(nl[0], dd[0], BK7)
            km = k_metrics(nl[0], dd[0], BK7)
            d3 = np.array([t["buffer"], t["metal"], t["top"]], float)
            samp = perturb(d3, np.array([True, True, mono_table()[c.idx] == 0]))
            _, ds = design_arrays(np.full(len(samp), c.idx), samp[:, 0], samp[:, 1], samp[:, 2])
            st = stability(nl[0], ds, NH, ND, dict(S=m["S"], fwhm=m["fwhm"], R_min=m["R_min"]))
            rows.append(dict(source="PRISMA", structure=f"{c.name} {t['buffer']:g}/{t['metal']:g}/{t['top']:g} nm",
                             prism="BK7", query=f"R_min<=0.1, max_fom, {label}", theta_res=m["theta_res"], S=m["S"],
                             fwhm=m["fwhm"], fwhm_d=m["fwhm_d"], R_min=m["R_min"], R_min_d=m["R_min_d"],
                             FoM=m["FoM"], valid=bool(m["valid"]), rule_check=reason_text(int(m["reason"])),
                             D_lo=km["D_lo"], D_hi=km["D_hi"], tool_yield=top["robustness_pm5pct"]["yield_"], **st))
    return pd.DataFrame(rows)


def figure(c: pd.DataFrame):
    from prisma.plotting import INK2, SERIES, plt, save, setup

    setup()
    sub = c[(c.prism == "BK7")].copy()
    sub["name"] = [("Published: " if s == "published" else "PRISMA: ") + st for s, st in zip(sub.source, sub.structure)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    y = np.arange(len(sub))[::-1]
    col = [SERIES[0] if s == "published" else SERIES[1] for s in sub.source]
    for ax, key, lab, log in [(axes[0], "FoM", "FoM = S / FWHM (1/RIU)", True),
                              (axes[1], "S", "S (deg/RIU)", False),
                              (axes[2], "stable_yield", "+-5 % thickness yield", False)]:
        ax.barh(y, sub[key].clip(lower=1e-3 if log else 0), color=col, height=0.7)
        ax.set_xlabel(lab)
        if log:
            ax.set_xscale("log")
    axes[0].set_yticks(y, sub["name"], fontsize=7)
    axes[2].set_xlim(0, 1)
    from matplotlib.patches import Patch
    axes[1].legend(handles=[Patch(color=SERIES[0], label="published LRSPR / SPR structure"),
                            Patch(color=SERIES[1], label="PRISMA design")], loc="lower right")
    fig.suptitle(f"Water-like sample n = {NH} -> {ND}, 633 nm, BK7 prism (all values from PRISMA's exact TMM)",
                 fontsize=10)
    fig.text(0.5, -0.03, "Yield: fraction of 200 copies with every thickness off by up to +-5 % whose S, FWHM and "
             "R_min stay within 3 %, 10 % and 0.05 of the design values.", ha="center", fontsize=7.5, color=INK2)
    save(fig, RESULTS / "figures" / "lrspr_comparison.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rerun-designs", action="store_true")
    args = ap.parse_args()
    t = RESULTS / "tables"
    a = part_a()
    a.to_csv(t / "lrspr_reproduction.csv", index=False)
    b, bs = part_b()
    pd.concat([b, bs.rename(columns={"claim": "check", "result": "paper"})]).to_csv(t / "lrspr_wark_checks.csv",
                                                                                     index=False)
    print(b.round(4).to_string(index=False))
    print(bs.to_string(index=False))
    c = part_c(args.rerun_designs)
    c.to_csv(t / "lrspr_comparison.csv", index=False)
    figure(c)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(c.drop(columns=["rule_check"]).round(4).to_string(index=False))
    print(c[["source", "structure", "prism", "rule_check"]].to_string(index=False))


if __name__ == "__main__":
    main()
