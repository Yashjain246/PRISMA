"""Publication figures (300 dpi PNG + PDF in results/figures/report_*).

1. pipeline diagram; 2. training curves (results/model/history.csv); 3. differentiable vs exact metric
scatter (500 validation designs, computed here); 4. NN vs baselines (results/tables/baselines.csv);
5. ablations (results/tables/ablations.csv); 6. robustness of the end-to-end designs
(results/designs/e2e/*/designs.json); 7. 2D-layer FoM penalty relative to BSA (results/tables/fom_map.csv).
Run: python scripts/report_figures.py [--skip-scatter]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from plasmoforge.plotting import INK, INK2, METAL_COLOR, SERIES, TOP_COLOR, plt, save, setup
from plasmoforge.settings import FIGURES, RESULTS, ROOT, TABLES


def out(fig, name):
    save(fig, FIGURES / f"report_{name}.png", pdf=True, dpi=300)


def pipeline():
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.2)
    ax.axis("off")
    w, h, y, gap = 1.5, 1.3, 1.7, 0.55
    xs = [0.1 + i * (w + gap) for i in range(5)]
    labels = ["targets\nS, FWHM, R_min\n+ n_h, n_d, θ_c\n+ config one-hot", "inverse NN\nMLP 4×256",
              "thicknesses\nbuffer, metal,\nBSA", "TF TMM\ncomplex128\nhealthy + diseased",
              "dip metrics\nθ_res, R_min,\nFWHM, S"]
    for x, txt in zip(xs, labels):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc="#eef5fd", ec=SERIES[0], lw=1.2))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.5, color=INK)
    for x1, x2 in zip(xs[:-1], xs[1:]):
        ax.add_patch(FancyArrowPatch((x1 + w + 0.08, y + h / 2), (x2 - 0.08, y + h / 2), arrowstyle="-|>",
                                     mutation_scale=12, color=INK2))
    xl, xn = xs[-1], xs[1] + w / 2
    ax.add_patch(FancyBboxPatch((xl, 0.2), w, 0.9, boxstyle="round,pad=0.05", fc="#fff1e8", ec=SERIES[1], lw=1.2))
    ax.text(xl + w / 2, 0.65, "loss: target error\n+ feasibility\npenalties", ha="center", va="center", fontsize=8.5)
    ax.add_patch(FancyArrowPatch((xl + w / 2, y - 0.08), (xl + w / 2, 1.2), arrowstyle="-|>", mutation_scale=12,
                                 color=INK2))
    ax.plot([xl - 0.08, xn], [0.65, 0.65], color=SERIES[1], ls="--", lw=1.2)
    ax.add_patch(FancyArrowPatch((xn, 0.65), (xn, y - 0.08), arrowstyle="-|>", mutation_scale=12,
                                 color=SERIES[1], ls="--"))
    ax.text(0.5 * (xn + xl), 0.75, "gradients through the exact optics (only NN weights update)",
            fontsize=8.5, color=SERIES[1], ha="center", va="bottom")
    out(fig, "pipeline")


def training_curves():
    h = pd.read_csv(RESULTS / "model" / "history.csv")  # final model
    a, b = h[h.stage == "A"], h[(h.stage == "B")]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
    ax[0].plot(a.epoch, a.train_mse, color=SERIES[0], label="train")
    ax[0].plot(a.epoch, a.val_mse, color=SERIES[1], label="validation")
    ax[0].set(yscale="log", xlabel="Stage A epoch", ylabel="MSE (normalised thickness)",
              title="Stage A: supervised warm start")
    ax[0].legend(frameon=False)
    bs = b.dropna(subset=["success"])
    ax[1].plot(bs.epoch + 1, 100 * bs.success, "o-", color=SERIES[0])
    ax[1].set(xlabel="Stage B epoch (0 = after warm start)", ylabel="Validation success (%)",
              title="Stage B: validation success (exact metrics)")
    bl = b.dropna(subset=["train_loss"])
    ax[2].plot(bl.epoch + 1, bl.train_loss, "o-", color=SERIES[0], ms=4)
    ax[2].set(xlabel="Stage B epoch", ylabel="Physics loss (training)", title="Stage B: training loss")
    fig.tight_layout()
    out(fig, "training_curves")


def metric_scatter(n=500):
    from plasmoforge.data import load_dataset, load_splits
    from plasmoforge.metrics_tf import evaluate_tf, find_windows
    from plasmoforge.physics_loss import layer_indices
    from plasmoforge.sampler import design_arrays

    z, sp = load_dataset(), load_splits()
    idx = np.random.default_rng(1).choice(sp["val"], n, replace=False)
    nl, d = design_arrays(z["cfg"][idx], z["d_buffer"][idx], z["d_metal"][idx], z["d_bsa"][idx])
    win = find_windows(nl, d, z["n_h"][idx], z["n_d"][idx], n_jobs=6)
    ex = win.exact
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    for v, col, lab in (("I", SERIES[0], "(I) interpolation"), ("S", SERIES[1], "(S) soft, τ = κ = 0.01")):
        m = evaluate_tf(layer_indices(z["cfg"][idx]), d, z["n_h"][idx], z["n_d"][idx], win, v, 0.01, 0.01)
        eF = np.abs(m["fwhm"].numpy() - ex["fwhm"]) / ex["fwhm"]
        eS = np.abs(m["S"].numpy() - ex["S"]) / np.abs(ex["S"])
        ax[0].scatter(ex["fwhm"], np.maximum(eF, 1e-16), s=8, color=col, alpha=0.6, lw=0, label=lab)
        ax[1].scatter(ex["S"], np.maximum(eS, 1e-16), s=8, color=col, alpha=0.6, lw=0, label=lab)
    for a_, lab, tol in zip(ax, ("FWHM (deg)", "S (deg/RIU)"), (0.10, 0.03)):
        a_.axhline(tol, color=INK2, lw=0.8, ls="--")
        a_.text(a_.get_xlim()[0], tol * 0.55, f"  success tolerance {tol:.0%}", fontsize=7.5, color=INK2)
        a_.set(yscale="log", xlabel=f"exact {lab}", ylabel=f"relative error of differentiable {lab.split()[0]}")
    ax[0].set(xscale="log")
    ax[0].legend(frameon=False, loc="center right")
    fig.suptitle(f"Differentiable vs exact metrics, {n} validation designs (floor at 1e-16)", fontsize=10)
    fig.tight_layout()
    out(fig, "metric_scatter")


def baselines():
    b = pd.read_csv(TABLES / "baselines.csv")
    names = {"nn": "NN lookup", "de": "Differential\nevolution", "multistart": "Multi-start\ngradient",
             "nn_only": "Inverse NN\n(ours)"}
    b["label"] = [names.get(m, "Inverse NN\n+ refine (ours)" if m.startswith("nn_refine") else m) for m in b.method]
    cols = [SERIES[1] if "ours" in l else "#9aa5b1" for l in b.label]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].bar(b.label, 100 * b.success, color=cols)
    for i, v in enumerate(100 * b.success):
        ax[0].text(i, v + 1, f"{v:.1f}", ha="center", fontsize=8)
    ax[0].set(ylabel="Success on 300 test targets (%)", ylim=(0, 110))
    ax[1].bar(b.label, b.sec_per_target, color=cols)
    for i, v in enumerate(b.sec_per_target):
        ax[1].text(i, v * 1.15, f"{v:.3g} s", ha="center", fontsize=8)
    ax[1].set(yscale="log", ylabel="Wall time per target (s)")
    for a_ in ax:
        a_.tick_params(axis="x", labelsize=7.5)
    fig.tight_layout()
    out(fig, "baselines")


def ablations():
    a = pd.read_csv(TABLES / "ablations.csv")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    lab = a.ablation.str.replace("_", " ")
    cols = [SERIES[1] if x == "full_short" else SERIES[0] for x in a.ablation]
    ax[0].barh(lab, 100 * a.success, color=cols)
    ref = 100 * a.loc[a.ablation == "full_short", "success"].iloc[0]
    ax[0].axvline(ref, color=INK2, ls="--", lw=0.8)
    ax[0].set(xlabel="Validation success, NN only (%)", xlim=(max(0, 100 * a.success.min() - 5), 100))
    ax[1].barh(lab, 100 * a.med_rel_dFWHM, color=cols)
    ax[1].set(xlabel="Median |ΔFWHM| / FWHM (%)")
    fig.suptitle("Ablations (Stage B 4 of 12 epochs, same seed, 2000 validation targets)", fontsize=10)
    fig.tight_layout()
    out(fig, "ablations")


def robustness():
    pts = []
    for f in sorted((RESULTS / "designs" / "e2e").glob("*/designs.json")):
        rep = json.loads(f.read_text(encoding="utf-8"))
        for r in rep["designs"]:
            if r["achieved"]["valid"]:
                pts.append((r["metal"], r["achieved"]["FWHM_deg"], r["robustness_pm5pct"]["yield_"],
                            r["robustness_pm5pct"]["theta_res_std_deg"]))
    P = pd.DataFrame(pts, columns=["metal", "fwhm", "yield", "theta_std"])
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for mtl, col in METAL_COLOR.items():
        q = P[P.metal == mtl]
        ax[0].scatter(q.fwhm, 100 * q["yield"], s=18, color=col, label=mtl)
        ax[1].scatter(q.fwhm, q.theta_std, s=18, color=col, label=mtl)
    ax[0].set(xscale="log", xlabel="FWHM (deg)", ylabel="±5 % thickness yield (%)")
    ax[1].set(xscale="log", yscale="log", xlabel="FWHM (deg)", ylabel="θ_res spread, std (deg)")
    from matplotlib.ticker import FormatStrFormatter, NullFormatter

    for a_ in ax:
        a_.set_xticks([0.02, 0.05, 0.1, 0.2, 0.5, 1.0])
        a_.xaxis.set_minor_formatter(NullFormatter())
        a_.xaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax[1].set_yticks([0.03, 0.05, 0.1, 0.2])
    ax[1].yaxis.set_minor_formatter(NullFormatter())
    ax[1].yaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax[0].legend(frameon=False)
    fig.suptitle("Fabrication robustness of returned designs (200 Monte-Carlo samples each)", fontsize=10)
    fig.tight_layout()
    out(fig, "robustness")


def penalty_2d():
    f = pd.read_csv(TABLES / "fom_map.csv")
    bsa = f[f.top == "BSA"].set_index(["preset", "buffer", "metal"]).FoM
    g = f[f.top != "BSA"].copy()
    g["rel"] = [100 * (r.FoM / bsa.get((r.preset, r.buffer, r.metal), np.nan) - 1) for r in g.itertuples()]
    g = g.dropna(subset=["rel"])
    tops = ["graphene", "MoS2", "MoSe2", "WS2", "WSe2", "MXene"]
    metals = list(METAL_COLOR)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    w = 0.8 / len(metals)
    for j, mtl in enumerate(metals):
        med = [g[(g.top == t) & (g.metal == mtl)].rel.median() for t in tops]
        ax.bar(np.arange(len(tops)) + (j - 1) * w, med, w, color=METAL_COLOR[mtl], label=mtl)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(range(len(tops)), tops)
    ax.set(ylabel="FoM change vs BSA (%)\nmedian over presets and buffers",
           title="Monolayer 2D top layers lower the best achievable FoM in LRSPR")
    ax.legend(frameon=False)
    fig.tight_layout()
    out(fig, "penalty_2d")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-scatter", action="store_true")
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    setup()
    figs = dict(pipeline=pipeline, training_curves=training_curves, metric_scatter=metric_scatter,
                baselines=baselines, ablations=ablations, robustness=robustness, penalty_2d=penalty_2d)
    for name, fn in figs.items():
        if (a.only and name not in a.only.split(",")) or (a.skip_scatter and name == "metric_scatter"):
            continue
        try:
            fn()
            print("ok", name, flush=True)
        except FileNotFoundError as e:
            print("skipped", name, "(missing input:", e.filename, ")", flush=True)
