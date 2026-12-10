"""Dataset exploration figures and tables.

(a) acceptance-rate heatmap (material combination x n_h bin), (b) S vs FWHM per buffer/metal,
(c) FWHM and FoM distributions per buffer and per top material, (d) best-FoM table per
(buffer, metal, top) near n_h = 1.38 and 1.335.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from plasmoforge.configs import all_configs
from plasmoforge.data import load_dataset
from plasmoforge.plotting import BUFFER_COLOR, INK2, SEQ, TOP_COLOR, plt, save, setup
from plasmoforge.settings import DATA, FIGURES, TABLES


def main():
    setup()
    z = load_dataset()
    acc = pd.read_csv(DATA / "dataset_acceptance.csv")
    cfgs = all_configs()
    df = pd.DataFrame(dict(cfg=z["cfg"], n_h=z["n_h"], n_d=z["n_d"], S=z["S"], fwhm=z["fwhm"],
                           R_min=z["R_min"], FoM=z["FoM"], d_buffer=z["d_buffer"], d_metal=z["d_metal"]))
    df["buffer"] = [cfgs[c].buffer for c in df.cfg]
    df["metal"] = [cfgs[c].metal for c in df.cfg]
    df["top"] = [cfgs[c].top for c in df.cfg]
    df["combo"] = [cfgs[c].combo for c in df.cfg]
    df["layers"] = [cfgs[c].layers for c in df.cfg]
    TABLES.mkdir(parents=True, exist_ok=True)

    # (a) acceptance per combo x n_h bin. n_h ~ U(1.33, 1.41) independently of acceptance, so attempts
    # per bin = attempts x bin share; stored valid rows are capped at the quota -> rescale by valid/stored.
    bins = np.linspace(1.33, 1.41, 9)
    acc["combo"] = acc.buffer + "/" + acc.metal + "/" + acc.top
    rows = []
    for combo, g in acc.groupby("combo"):
        sub = df[df.combo == combo]
        stored = max(len(sub), 1)
        scale = g.valid.sum() / stored
        cnt, _ = np.histogram(sub.n_h, bins)
        rows.append(cnt * scale / (g.attempts.sum() / (len(bins) - 1)))
    combos = sorted(acc.combo.unique(), key=lambda c: (c.split("/")[0], c.split("/")[1], c.split("/")[2]))
    order = {c: i for i, c in enumerate(sorted(acc.combo.unique()))}
    H = np.array([rows[order[c]] for c in combos])
    pd.DataFrame(H, index=combos, columns=[f"{a:.2f}-{b:.2f}" for a, b in zip(bins[:-1], bins[1:])]).to_csv(
        TABLES / "dataset_acceptance_by_nh.csv")
    fig, ax = plt.subplots(figsize=(6.5, 15))
    im = ax.imshow(H * 100, aspect="auto", cmap=SEQ, interpolation="nearest")
    ax.set_yticks(range(len(combos)), combos, fontsize=6)
    ax.set_xticks(range(len(bins) - 1), [f"{(a + b) / 2:.3f}" for a, b in zip(bins[:-1], bins[1:])], rotation=45)
    ax.set(xlabel="Healthy sample index n_h (bin centre, RIU)", title="Acceptance rate of random designs (%)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Acceptance (%)", shrink=0.4)
    save(fig, FIGURES / "dataset_acceptance_heatmap.png")

    # (b) S vs FWHM per buffer x metal, coloured by top material (2D at L = 1 and BSA only, for legibility)
    sub = df[(df.layers <= 1)]
    fig, axes = plt.subplots(4, 3, figsize=(10, 11), sharex=True, sharey=True)
    for i, b in enumerate(["MgF2", "LiF", "CYTOP", "TeflonAF"]):
        for j, m in enumerate(["Ag", "Au", "Cu"]):
            ax = axes[i, j]
            for top, col in TOP_COLOR.items():
                s = sub[(sub.buffer == b) & (sub.metal == m) & (sub.top == top)]
                ax.scatter(s.fwhm, s.S, s=4, color=col, alpha=0.5, lw=0, label=top)
            ax.set_xscale("log")
            ax.set_title(f"{b} / {m}")
            if i == 3:
                ax.set_xlabel("FWHM (deg)")
            if j == 0:
                ax.set_ylabel("S (deg/RIU)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=7, markerscale=3, title="Top layer (2D: 1 layer)")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, FIGURES / "dataset_S_vs_FWHM.png")

    # (c) distributions per buffer and per top material
    fig, ax = plt.subplots(2, 2, figsize=(10, 7))
    for k, (col, cmap) in enumerate([("buffer", BUFFER_COLOR), ("top", TOP_COLOR)]):
        keys = list(cmap)
        for r, q in enumerate(["fwhm", "FoM"]):
            data = [np.log10(df[df[col] == kk][q]) for kk in keys]
            bp = ax[r, k].boxplot(data, tick_labels=keys, showfliers=False, patch_artist=True, widths=0.5)
            for patch, kk in zip(bp["boxes"], keys):
                patch.set(facecolor=cmap[kk], edgecolor=INK2, alpha=0.85)
            for med in bp["medians"]:
                med.set(color="#191919")
            ax[r, k].set_ylabel(f"log10 {'FWHM (deg)' if q == 'fwhm' else 'FoM (1/RIU)'}")
            ax[r, k].set_title(f"{'FWHM' if q == 'fwhm' else 'FoM'} by {col}")
    fig.tight_layout()
    save(fig, FIGURES / "dataset_distributions.png")

    # (d) best FoM per (buffer, metal, top) near 1.38 and 1.335
    out = []
    for nh0 in (1.38, 1.335):
        s = df[np.abs(df.n_h - nh0) <= 0.005]
        best = s.loc[s.groupby("combo").FoM.idxmax()]
        for _, r in best.iterrows():
            out.append(dict(n_h_near=nh0, combo=r.combo, buffer=r.buffer, metal=r.metal, top=r.top,
                            layers=r.layers, FoM=r.FoM, S=r.S, fwhm=r.fwhm, R_min=r.R_min, n_h=r.n_h,
                            d_buffer=r.d_buffer, d_metal=r.d_metal, n_rows=int((s.combo == r.combo).sum())))
    bt = pd.DataFrame(out).sort_values(["n_h_near", "FoM"], ascending=[True, False])
    bt.to_csv(TABLES / "dataset_best_fom.csv", index=False)
    summ = df.groupby(["buffer"]).agg(n=("S", "size"), med_fwhm=("fwhm", "median"), med_FoM=("FoM", "median"),
                                      med_S=("S", "median"))
    summ.to_csv(TABLES / "dataset_summary_by_buffer.csv")
    df.groupby("top").agg(n=("S", "size"), med_fwhm=("fwhm", "median"), med_FoM=("FoM", "median"),
                          med_S=("S", "median")).to_csv(TABLES / "dataset_summary_by_top.csv")
    df.groupby("metal").agg(n=("S", "size"), med_fwhm=("fwhm", "median"), med_FoM=("FoM", "median"),
                            med_S=("S", "median")).to_csv(TABLES / "dataset_summary_by_metal.csv")
    print(summ)
    for nh0 in (1.38, 1.335):
        print(f"\nTop 12 combos by best FoM near n_h={nh0}")
        print(bt[bt.n_h_near == nh0].head(12)[["combo", "FoM", "S", "fwhm", "R_min", "n_rows"]].round(3).to_string())


if __name__ == "__main__":
    main()
