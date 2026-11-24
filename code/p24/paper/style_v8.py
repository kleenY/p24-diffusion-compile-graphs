"""Journal-style matplotlib settings for the v8 paper figures (2026-12-07).  CPU only; no torch.

Differences from style.py (kept unchanged for the earlier figures): serif STIX fonts that match the Times text of the
IEEE template, Okabe-Ito colour-blind-safe palette with a fixed colour per method, 7-8 pt text, light axes.
Determinism: SOURCE_DATE_EPOCH fixed, pdf.fonttype 42, savefig(metadata={'CreationDate': None}).
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("SOURCE_DATE_EPOCH", "1700000000")

ROOT = Path(__file__).resolve().parents[3]                       # <project>/code/p24/paper/style_v8.py -> <project>
FIG_DIR = Path(os.environ["P24_FIG_OUT"]) if os.environ.get("P24_FIG_OUT") else ROOT / "paper/latex/figs_v8"   # P24_FIG_OUT: write the figures elsewhere
COL_W, FULL_W = 3.5, 7.16                                         # IEEEtran single column / full text width (in)

# Okabe & Ito (2008) colour-blind-safe palette; one fixed colour per method across all figures.
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
      "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7", "grey": "#999999"}
METHOD_COLOR = {"B0": OI["black"], "Eager": OI["black"],
                "B1": OI["blue"], "Compile-on-first-use": OI["blue"],
                "Ours": OI["vermillion"],
                "AOT": OI["green"], "AOT-all": OI["green"],
                "AOT-K": OI["sky"],
                "B4": OI["purple"], "Capture-on-first-use": OI["purple"],
                "B5": OI["orange"], "LRU": OI["orange"]}
METHOD_MARKER = {"B0": "o", "B1": "s", "Ours": "D", "AOT": "^", "AOT-K": "v", "B4": "P", "B5": "X"}
INK, INK2, AXIS, GRID = "#1a1a1a", "#4d4d4d", "#4d4d4d", "#e6e6e6"


def mpl(base_size: float = 7.5):
    """Import matplotlib (Agg) with the v8 rcParams; returns pyplot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
        "font.size": base_size, "axes.labelsize": base_size, "axes.titlesize": base_size,
        "xtick.labelsize": base_size - 0.5, "ytick.labelsize": base_size - 0.5, "legend.fontsize": base_size - 0.5,
        "axes.linewidth": 0.6, "axes.edgecolor": AXIS, "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.direction": "out", "ytick.direction": "out",
        "lines.linewidth": 1.1, "lines.markersize": 3.5, "legend.frameon": False, "legend.handlelength": 1.6,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.01,
    })
    return plt


def style_ax(ax, grid: bool = True):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    if grid:
        ax.grid(True, axis="y", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)


def panel_label(ax, text: str, x: float = -0.16, y: float = 1.04):
    ax.text(x, y, text, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")


def save(fig, name: str, png_dpi: int = 300):
    """Save <FIG_DIR>/<name>.pdf (vector, deterministic) and a PNG preview for visual review."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.pdf", format="pdf", metadata={"CreationDate": None}, facecolor="white")
    fig.savefig(FIG_DIR / f"{name}.png", format="png", dpi=png_dpi, facecolor="white")
