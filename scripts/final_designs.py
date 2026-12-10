"""Maximum-FoM designs (R_min <= 0.1, valid dip) for every preset.

For every preset and every material combination with 2D layers at L = 1 (4 x 3 x 7 = 84 combinations):
start from the trained network's proposals for three ambitious targets (S = 55 deg/RIU, FWHM in
{0.01, 0.03, 0.1} deg, R_min = 0.05), run the rules-mode optimiser (objective max FoM, rule
R_min <= 0.1) and keep the best exact design. Outputs:

* results/tables/fom_map.csv           - every (preset, combination) best design (exact metrics)
* results/tables/final_designs.csv     - the case families A-E
* results/figures/fom_heatmap.png/pdf  - 10.2 best FoM, combinations x presets
* results/figures/final_designs_<preset>.png - R(theta) of each family's best design

Run: python scripts/final_designs.py [--jobs 6] [--steps 60]
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from plasmoforge.configs import all_configs, onehot_matrix
from plasmoforge.data import CONT, continuous_inputs
from plasmoforge.design import load_model, rules_refine
from plasmoforge.materials import load_samples
from plasmoforge.model import unit_to_thickness
from plasmoforge.plotting import SEQ, SERIES, plt, save, setup
from plasmoforge.sampler import design_arrays
from plasmoforge.settings import FIGURES, TABLES
from plasmoforge.tmm_np import critical_angle_deg, reflectance, stack

FAMILIES = {
    "A": ("MgF2", "Ag", ["BSA", "WS2", "WSe2", "graphene"]),
    "B": ("MgF2", "Au", ["BSA", "WS2", "WSe2"]),
    "C": ("MgF2", "Cu", ["graphene", "BSA"]),
    "D": ("CYTOP", ["Ag", "Au"], ["BSA"]),  # water-like preset only
    "E": ("LiF", ["Ag", "Au"], ["BSA", "WS2"]),
}
FWHM_STARTS = (0.01, 0.03, 0.1)


def family_of(c, preset):
    out = []
    for f, (buf, metals, tops) in FAMILIES.items():
        metals = [metals] if isinstance(metals, str) else metals
        if f == "D" and preset != "water_like_generic":
            continue
        if c.buffer == buf and c.metal in metals and c.top in tops:
            out.append(f)
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--chunk", type=int, default=600)
    ap.add_argument("--plot-only", action="store_true", help="redraw figures from results/tables/fom_map.csv")
    a = ap.parse_args()
    t0 = time.time()
    if a.plot_only:
        full = pd.read_csv(TABLES / "fom_map.csv").fillna({"family": ""})
        full["combo"] = [all_configs()[c].combo for c in full.cfg]
        fam = full[full.family != ""].copy()
        fam = fam.assign(family=fam.family.str[0])
        plots(full, fam, load_samples())
        return
    model, norm, heads = load_model()
    cfgs = [c for c in all_configs() if not c.is_2d or c.layers == 1]
    presets = load_samples()
    rows = []  # (preset, cfg idx, nh, nd, start)
    for p, s in presets.items():
        for c in cfgs:
            for F in FWHM_STARTS:
                rows.append((p, c.idx, s.n_healthy, s.n_diseased, F))
    P = pd.DataFrame(rows, columns=["preset", "cfg", "n_h", "n_d", "fwhm_start"])
    n = len(P)
    th_c = critical_angle_deg(P.n_h.to_numpy(), 1.51508)
    cont = continuous_inputs(np.full(n, 55.0), P.fwhm_start.to_numpy(), np.full(n, 0.05), P.n_h.to_numpy(),
                             P.n_d.to_numpy(), th_c)
    zc = norm(cont)
    if getattr(model, "drop_theta_c", False):
        zc[:, CONT.index("theta_c")] = 0.0
    X = np.concatenate([zc, onehot_matrix()[P.cfg.to_numpy()]], 1).astype(np.float32)
    U = model(X, training=False).numpy().astype(np.float64)
    if U.ndim == 3:
        U = U[:, 0]
    rules = [("R_min", "<=", 0.1)]
    keys, mets, Us = np.empty(n), [], np.empty((n, 3))
    for i in range(0, n, a.chunk):
        sl = slice(i, min(i + a.chunk, n))
        u, m, k = rules_refine(P.cfg.to_numpy()[sl], U[sl], P.n_h.to_numpy()[sl], P.n_d.to_numpy()[sl], rules,
                               "max_fom", steps=a.steps, n_jobs=a.jobs)
        keys[sl], Us[sl] = k, u
        mets.append(pd.DataFrame({kk: np.asarray(v) for kk, v in m.items() if np.ndim(v) == 1}))
        print(f"{sl.stop}/{n} designs optimised ({time.time() - t0:.0f}s)", flush=True)
    M = pd.concat(mets, ignore_index=True)
    d = unit_to_thickness(Us, P.cfg.to_numpy()).numpy()
    allc = all_configs()
    full = pd.concat([P, M[["theta_res", "R_min", "fwhm", "S", "FoM", "valid"]]], axis=1)
    full["key"] = keys
    full["d_buffer"], full["d_metal"], full["d_top"] = d[:, 0], d[:, 1], d[:, 2]
    full["ok"] = full["valid"].astype(bool) & (full["R_min"] <= 0.1)
    full = full.sort_values("key").groupby(["preset", "cfg"], as_index=False).first()
    full["config"] = [allc[c].name for c in full.cfg]
    full["combo"] = [allc[c].combo for c in full.cfg]
    full["buffer"] = [allc[c].buffer for c in full.cfg]
    full["metal"] = [allc[c].metal for c in full.cfg]
    full["top"] = [allc[c].top for c in full.cfg]
    full["family"] = [family_of(allc[c], p) for c, p in zip(full.cfg, full.preset)]
    full.loc[~full.ok, "FoM"] = np.nan
    TABLES.mkdir(parents=True, exist_ok=True)
    cols = ["preset", "n_h", "n_d", "family", "cfg", "config", "buffer", "metal", "top", "d_buffer", "d_metal", "d_top",
            "theta_res", "S", "fwhm", "R_min", "FoM", "ok", "fwhm_start"]
    full[cols].to_csv(TABLES / "fom_map.csv", index=False)
    fam = full[full.family != ""].copy()
    fam = fam.assign(family=fam.family.str[0])
    fam[cols].sort_values(["preset", "family", "FoM"], ascending=[True, True, False]).to_csv(
        TABLES / "final_designs.csv", index=False)
    plots(full, fam, presets)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


def plots(full, fam, presets):
    """FoM heatmap and per-preset R(theta) figures of each family's best design."""
    setup()
    order_p = list(presets)
    H = full.pivot(index="combo", columns="preset", values="FoM")[order_p]
    combos = sorted(H.index, key=lambda s: (s.split("/")[0], s.split("/")[1], s.split("/")[2] != "BSA", s))
    H = H.loc[combos]
    fig, ax = plt.subplots(figsize=(8.5, 17))
    im = ax.imshow(np.log10(H.to_numpy(float)), cmap=SEQ, aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(len(order_p)), order_p, rotation=60, ha="right")
    ax.set_yticks(range(len(combos)), combos, fontsize=7)
    for (i, j), v in np.ndenumerate(H.to_numpy(float)):
        txt = "–" if not np.isfinite(v) else f"{v:.0f}"
        ax.text(j, i, txt, ha="center", va="center", fontsize=5.5,
                color="white" if np.isfinite(v) and np.log10(v) > np.nanpercentile(np.log10(H.to_numpy(float)), 70)
                else "#191919")
    cb = fig.colorbar(im, ax=ax, shrink=0.4)
    cb.set_label("log10 best FoM (1/RIU)")
    ax.set_title("Best FoM per material combination and preset\n(R_min ≤ 0.1, 2D layers at L = 1, – = no valid design)")
    save(fig, FIGURES / "fom_heatmap.png", pdf=True, dpi=300)

    # R(theta) of each family's best design per preset
    for p in order_p:
        f = fam[fam.preset == p].sort_values("FoM", ascending=False).groupby("family").first().reset_index()
        f = f[f.ok]
        if not len(f):
            continue
        fig, axs = plt.subplots(1, len(f), figsize=(3.6 * len(f), 3.2), squeeze=False)
        for ax, (_, r) in zip(axs[0], f.iterrows()):
            nl, dd = design_arrays(np.array([int(r.cfg)]), r.d_buffer, r.d_metal, r.d_top)
            w = max(6 * r.fwhm, 0.3)
            th_d = r.theta_res + r.S * (r.n_d - r.n_h)
            th = np.linspace(min(r.theta_res, th_d) - w, max(r.theta_res, th_d) + w, 3000)
            for nn, lab, col in ((r.n_h, "healthy", SERIES[0]), (r.n_d, "diseased", SERIES[1])):
                ax.plot(th, reflectance(stack(1.51508, nl[0], nn), dd[0], th), color=col, lw=1.4, label=lab)
            ax.set_title(f"{r.family}: {r.config}\nFoM {r.FoM:.0f}, FWHM {r.fwhm:.3f}°", fontsize=8)
            ax.set_xlabel("Angle (deg)")
        axs[0][0].set_ylabel("Reflectance R_p")
        axs[0][0].legend(frameon=False, fontsize=7)
        fig.suptitle(f"{p}: n {presets[p].n_healthy} → {presets[p].n_diseased}", fontsize=9)
        fig.tight_layout()
        save(fig, FIGURES / f"final_designs_{p}.png")


if __name__ == "__main__":
    main()
