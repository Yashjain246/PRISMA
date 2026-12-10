"""Shared matplotlib style: 150 dpi, recessive grid/axes, thin marks, fixed categorical hue order.

Colours follow the entity, never its rank: each top material, buffer and metal has a fixed colour.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQ = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)

TOP_COLOR = dict(zip(["BSA", "graphene", "MoS2", "MoSe2", "WS2", "WSe2", "MXene"], SERIES))
BUFFER_COLOR = dict(zip(["MgF2", "LiF", "CYTOP", "TeflonAF"], SERIES))
METAL_COLOR = dict(zip(["Ag", "Au", "Cu"], SERIES))


def setup():
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 2.0, "legend.frameon": False, "legend.fontsize": 8,
        "axes.prop_cycle": matplotlib.cycler(color=SERIES),
    })


def save(fig, path, pdf: bool = False, dpi: int = 150):
    """Save PNG (and PDF for publication figures)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    if pdf:
        fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
