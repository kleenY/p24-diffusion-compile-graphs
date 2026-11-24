"""v8 column-width regime map, W2 only (data, series and markers identical to fig_regime_v8; original script scripts/regime_fig_v2_S5.py, page 2).

(a) empty caches (build charged per process), (b) warm disk cache; total time / Eager versus N.  3.5 in wide.
Clipping: panel (a) none (log y, 0.7-230); panel (b) y limited to 0.6-1.6, so Compile-on-first-use (up to ~5x at N=100, 1.38 at N=1000) leaves the panel at N=100.
    cd code; python -B -m p24.paper.figs_v8.fig_regime_col_v8 [--check]
--check compares the plotted arrays of both panels with the original's W2 panels (original cmd_plot run into a scratch directory).  CPU only.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "code"))

import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator  # noqa: E402

from p24.paper import style_v8 as sv  # noqa: E402
from p24.paper.figs_v8 import fig_regime_v8 as F  # noqa: E402

FIG_NAME = "fig_regime_col"
FIG_SIZE = (sv.COL_W, 1.74)
WL = "W2"
YLIM = {"empty": (0.7, 230), "disk": (0.6, 1.6)}
TICKS = {"empty": [1, 2, 5, 10, 50, 200], "disk": [0.6, 0.8, 1.0, 1.2, 1.4, 1.6]}


def make_figure():
    plt = sv.mpl(6.8)
    g, rp, ad = F.load()
    fig, axs = plt.subplots(1, 2, figsize=FIG_SIZE, facecolor="white")
    for ax, cache, lab in zip(axs, ("empty", "disk"), ("(a) Empty caches", "(b) Warm disk cache")):
        sv.style_ax(ax)
        F.draw_panel(ax, g, rp, ad, cache, WL)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(*YLIM[cache])
        ax.yaxis.set_major_locator(FixedLocator(TICKS[cache]))
        ax.yaxis.set_major_formatter(FixedFormatter([f"{t:g}" for t in TICKS[cache]]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xticks(F.NS)
        ax.set_xticklabels([str(n) if n < 1000 else f"{n // 1000}k" for n in F.NS])
        ax.minorticks_off()
        ax.grid(True, axis="x", color=sv.GRID, linewidth=0.4)
        ax.set_xlabel("Requests per process $N$", labelpad=1)
        ax.set_title(lab, loc="left", fontsize=6.8, pad=2.5)
    axs[0].set_ylabel("Total time / Eager", labelpad=1.5)
    H = []
    for k, lab in (("B1", "Compile on first use"), ("Ours", "Ours"), ("AOT", "AOT-all"), ("AOT-K", "AOT-K")):
        H.append(Line2D([], [], color=sv.METHOD_COLOR[k], marker=sv.METHOD_MARKER[k], ms=3.2, lw=1.0, mew=0, label=lab))
    H.append(Line2D([], [], color=sv.METHOD_COLOR["Eager"], lw=0.6, label="Eager"))
    H.append(Line2D([], [], color="0.4", lw=1.0, label="Simulator"))
    H.append(Line2D([], [], color="0.4", marker="o", mfc="none", mew=0.9, ms=3.6, lw=0, label=r"Real replay, disk, $N\leq10^3$"))
    H.append(Line2D([], [], color="0.4", marker="*", mfc="0.4", mec="black", mew=0.4, ms=6, lw=0, label=r"Real replay, $N{=}10^4$ or empty"))
    fig.legend(handles=H, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.025), columnspacing=0.8, handletextpad=0.35, labelspacing=0.2,
               fontsize=5.6, handlelength=1.5)
    fig.subplots_adjust(left=0.115, right=0.995, bottom=0.185, top=0.79, wspace=0.28)
    return fig, axs


def run_check(axs) -> float:
    def arrays(ax):                                           # same extraction as F.artist_arrays, for one axes
        out = []
        for ln in ax.lines:
            x, y = np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)
            if len(x) == 2 and np.allclose(y, 1.0) and np.allclose(x, [0, 1]):
                continue
            out.append(("line", x, y))
        for col in ax.collections:
            off = np.asarray(col.get_offsets(), float)
            out.append(("scatter", off[:, 0], off[:, 1]))
        return out
    mine = {c: arrays(axs[j]) for j, c in enumerate(("empty", "disk"))}
    ref = F.original_arrays()
    worst, n = 0.0, 0
    for j, (cache, row) in enumerate((("empty", 0), ("disk", 1))):
        a, b = ref[(row, 1)], mine[cache]                     # original W2 panel = column 1
        assert len(a) == len(b), (cache, len(a), len(b))
        for (ka, xa, ya), (kb, xb, yb) in zip(a, b):
            assert ka == kb and len(xa) == len(xb)
            worst = max(worst, float(np.max(np.abs(xa - xb))), float(np.max(np.abs(ya - yb))))
            n += 1
    print(f"CHECK fig_regime_col: {n} artists in 2 W2 panels vs original page-2 W2 panels; max abs difference = {worst:.3g}")
    return worst


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    fig, axs = make_figure()
    sv.save(fig, FIG_NAME)
    print("wrote", sv.FIG_DIR / f"{FIG_NAME}.pdf")
    if a.check:
        run_check(axs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
