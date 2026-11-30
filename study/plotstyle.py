"""One plotting style for every study figure (PNG, labelled axes with units).

Colours follow the entity, never the rank: each method keeps its colour in
every figure of every step. Slots come from the validated categorical order
(blue, orange, aqua, yellow, magenta, ...); the keep-out-free convex bound is a
neutral reference, not a categorical series.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, INK_2, MUTED, RULE, GRID = "#0b0b0b", "#52514e", "#898781", "#c3c2b7", "#e1e0d9"
SURFACE = "#fcfcfb"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]

METHOD_COLORS = {
    "scp_reslot": CAT[0],   # highlighted method
    "scp_sat2": CAT[1],
    "scp_all": CAT[2],
    "cw": CAT[3],
    "convex": MUTED,        # reference bound
}

STYLE = {
    "font.family": ["Arial", "DejaVu Sans"], "font.size": 12,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": RULE, "axes.labelcolor": INK_2, "axes.labelsize": 12,
    "axes.titlesize": 13, "axes.titlecolor": INK, "axes.titlelocation": "left",
    "axes.titleweight": "bold", "text.color": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "xtick.labelsize": 11, "ytick.labelsize": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 11,
    "lines.linewidth": 2.0, "lines.markersize": 6,
    "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
    "svg.fonttype": "path", "xtick.major.size": 3.5, "ytick.major.size": 3.5,
}
plt.rcParams.update(STYLE)
FIGSIZE = (8.0, 4.5)


def new_fig(title: str, subtitle: str | None = None, figsize=FIGSIZE, ncols: int = 1, **kw):
    plt.rcParams.update(STYLE)  # re-apply: other modules (legacy scripts) change rcParams
    fig, ax = plt.subplots(1, ncols, figsize=figsize, **kw)
    fig.suptitle(title, x=0.01, ha="left", fontsize=14, fontweight="bold", color=INK)
    if subtitle:
        fig.text(0.01, 0.905, subtitle, ha="left", fontsize=11, color=INK_2)
    return fig, ax


def save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path)
    plt.close(fig)
    return path
