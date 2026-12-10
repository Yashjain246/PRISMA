"""Regression against a published long-range SPR experiment (SF10 prism, 814 nm).

SF10 prism (1.711), λ = 814 nm, water 1.328, CYTOP 1.336, Cr 3.186+3.47i (1 nm), Au 0.185+5.11i.
Run: ``python -m plasmoforge.benchmark`` -> prints numbers, writes results/figures/benchmark_check.png and
results/tables/benchmark_check.csv.
"""
from __future__ import annotations

import numpy as np

from .metrics_np import dip_on_grid, find_dips
from .settings import FIGURES, TABLES
from .tmm_np import critical_angle_deg, reflectance

WL = 814.0
SF10, CYTOP, WATER = 1.711, 1.336, 1.328
CR, AU = 3.186 + 3.47j, 0.185 + 5.11j


def conv_stack():
    return np.array([SF10, CR, AU, WATER]), np.array([1.0, 45.0])


def lrspr_stack(au=32.0, cytop=1180.0):
    return np.array([SF10, CYTOP, CR, AU, WATER]), np.array([cytop, 1.0, au])


def main_dip(n, d):
    """Main dip via the 3-stage zoom (same code path as the project metrics)."""
    th_c = critical_angle_deg(WATER, SF10)
    r = find_dips(n[None], d[None], np.array([th_c]), WL)
    return r.theta_res[0], r.R_min[0], r.fwhm[0]


def window_dip(n, d, lo=50.95, hi=53.5, step=0.0005):
    """Dip restricted to the long-range window (as in the reference script)."""
    th = np.arange(lo, hi, step)[None]
    m = dip_on_grid(th, reflectance(n[None], d[None], th, WL))
    return m["theta_res"][0], m["R_min"][0], m["fwhm"][0]


def run(save: bool = True) -> dict:
    th_c = float(critical_angle_deg(WATER, SF10))
    conv = main_dip(*conv_stack())
    lr = main_dip(*lrspr_stack())
    sweep = [(au, *window_dip(*lrspr_stack(au))) for au in range(10, 61, 5)]
    best_au = min(sweep, key=lambda s: s[2])[0]
    out = dict(theta_c=th_c, conv_theta=conv[0], conv_Rmin=conv[1], conv_fwhm=conv[2],
               lr_theta=lr[0], lr_Rmin=lr[1], lr_fwhm=lr[2], best_au=best_au, sweep=sweep)
    if save:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import pandas as pd

        FIGURES.mkdir(parents=True, exist_ok=True)
        TABLES.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            [dict(quantity="critical_angle_deg", ours=th_c, published=50.91),
             dict(quantity="conventional_fwhm_deg", ours=conv[2], published=1.19),
             dict(quantity="lrspr_fwhm_deg", ours=lr[2], published=0.146),
             dict(quantity="best_au_nm", ours=best_au, published=30)]
        ).to_csv(TABLES / "benchmark_check.csv", index=False)
        th = np.arange(49, 62, 0.001)
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
        n, d = conv_stack()
        ax[0].plot(th, reflectance(n, d, th, WL), label=f"Conventional Au 45 nm: FWHM {conv[2]:.3f} deg")
        n, d = lrspr_stack()
        ax[0].plot(th, reflectance(n, d, th, WL), label=f"LRSPR CYTOP 1180/Au 32 nm: FWHM {lr[2]:.3f} deg")
        ax[0].axvline(th_c, color="k", ls=":", lw=1, label=f"critical angle {th_c:.2f} deg")
        ax[0].set(xlabel="Angle of incidence (deg)", ylabel="Reflectance R_p",
                  title="Published LRSPR experiment (SF10, 814 nm, water)")
        ax[0].legend(fontsize=8)
        th2 = np.arange(50.95, 53.5, 0.0005)
        for au in (20, 30, 40, 50, 60):
            n, d = lrspr_stack(au)
            ax[1].plot(th2, reflectance(n, d, th2, WL), lw=1.2, label=f"Au {au} nm")
        ax[1].set(xlabel="Angle of incidence (deg)", ylabel="Reflectance R_p",
                  title=f"LRSPR vs Au thickness (lowest R_min at {best_au} nm)")
        ax[1].legend(fontsize=8)
        for a in ax:
            a.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIGURES / "benchmark_check.png", dpi=150)
        plt.close(fig)
    return out


if __name__ == "__main__":
    r = run()
    print(f"critical angle {r['theta_c']:.3f} deg (paper 50.91)")
    print(f"conventional: theta {r['conv_theta']:.3f}  Rmin {r['conv_Rmin']:.3f}  FWHM {r['conv_fwhm']:.3f} (paper 1.19)")
    print(f"LRSPR:        theta {r['lr_theta']:.3f}  Rmin {r['lr_Rmin']:.3f}  FWHM {r['lr_fwhm']:.4f} (paper 0.146)")
    for s in r["sweep"]:
        print(f"  Au {s[0]:2d} nm: theta {s[1]:.3f}  Rmin {s[2]:.3f}  FWHM {s[3]:.4f}")
    print(f"lowest R_min at Au = {r['best_au']} nm (paper 30)")
