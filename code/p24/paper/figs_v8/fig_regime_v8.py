"""v8 re-render of the regime map (page 2 of results/S5/regime_v2/fig_regime_v2.pdf; original script scripts/regime_fig_v2_S5.py).

Same data (results/S4X/regime/regime_grid.csv, regime_realpoints.csv, results/S5/regime_v2/regime_realpoints_add_S5.csv), same series, same
real-replay markers; new journal style (p24.paper.style_v8).  Full width 7.16 in, 2 x 4 panels.
    cd code; python -B -m p24.paper.figs_v8.fig_regime_v8 [--check]
Writes paper/latex/figs_v8/fig_regime.{pdf,png}.  --check compares every plotted array with the one the original script draws
(the original cmd_plot is run into a scratch directory; no original output is touched).  CPU only.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]                 # <project>/code/p24/paper/figs_v8/this file -> <project>
sys.path.insert(0, str(ROOT / "code"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from p24.paper import style_v8 as sv  # noqa: E402
from scripts.regime_S4X import NS, OUT, WLS  # noqa: E402

OUT_V2 = ROOT / "results/S5/regime_v2"
FIG_NAME = "fig_regime"
FIG_SIZE = (sv.FULL_W, 2.5)
WL_TITLE = {"W1": "W1 one shape", "W2": "W2 skewed", "W3": "W3 uniform", "W5": "W5 cold burst"}
ROW_TITLE = {"empty": "Empty caches (build charged per process)", "disk": "Warm disk cache"}
# original policy names -> method key of style_v8
KEY = {"B1": "B1", "Ours": "Ours", "B1-AOT": "AOT", "B1-AOT-K": "AOT-K", "B1-AOT|cold": "AOT", "B1-AOT-K|cold": "AOT-K"}
TICKS_SHOWN = {"empty": [1, 2, 5, 10, 50, 200], "disk": [0.75, 0.9, 1.0, 1.25, 1.5]}
TICKS_LIM = {"empty": [0.8, 200], "disk": [0.75, 1.5]}      # original: ylim = (first/1.15, last*1.15) of its tick list


def load(out_v2: Path = OUT_V2):
    g = pd.read_csv(OUT / "regime_grid.csv")
    rp = pd.read_csv(OUT / "regime_realpoints.csv")
    ad = pd.read_csv(out_v2 / "regime_realpoints_add_S5.csv")
    return g, rp, ad


def draw_panel(ax, g, rp, ad, cache: str, wl: str, dx=None):
    """Draw one panel in the same order as the original page-2 code; returns nothing (artists are read back by the check).

    dx: optional {method key: multiplicative x offset} applied to the real-replay markers only (open markers and stars), so that markers
    of different methods at the same N do not hide each other on the log axis; the simulator lines are never shifted.  None = no shift."""
    dx = dx or {}
    def series(world, policy):
        return g[(g.world == world) & (g.cache == cache) & (g.workload == wl) & (g.policy == policy) & (g.budget == "default")].sort_values("N")

    def line(x, p, ls, ms, lw):
        k = KEY[p]
        ax.plot(x.N, x.ratio_B0_median, color=sv.METHOD_COLOR[k], marker=sv.METHOD_MARKER[k], ms=ms, lw=lw, ls=ls,
                zorder=4 if k == "Ours" else 3, markeredgewidth=0)

    ax.axhline(1.0, color=sv.METHOD_COLOR["Eager"], lw=0.6, zorder=1)
    if cache == "disk":
        for p in ("B1", "Ours", "B1-AOT", "B1-AOT-K"):
            line(series("V2", p), p, "-", 3.0, 1.0)
        for p in ("B1", "Ours"):
            line(series("S3", p), p, (0, (3, 1.6)), 2.4, 0.7)
        pts = rp[(rp.workload == wl) & (rp.den == "B0")]
        for num in ("B1", "Ours", "B1-AOT", "B1-AOT-K"):
            q = pts[pts.num == num]
            if len(q):
                k = KEY[num]
                ax.scatter(q.N * dx.get(k, 1.0), q.ratio_measured, facecolors="none", edgecolors=sv.METHOD_COLOR[k], marker=sv.METHOD_MARKER[k], s=34 if not dx else 26,
                           lw=0.9, zorder=5)
    else:
        for p in ("B1", "Ours"):
            line(series("S3", p), p, "-", 3.0, 1.0)
        for p in ("B1-AOT|cold", "B1-AOT-K|cold"):
            line(series("V2", p), p, "-", 3.0, 1.0)
    q = ad[(ad.cache == cache) & (ad.workload == wl) & (ad.den == "B0")]
    for _, r in q.iterrows():
        k = KEY[r.num]
        ax.scatter([r.N * dx.get(k, 1.0)], [r.ratio_measured], color=sv.METHOD_COLOR[k], marker="*", s=40 if not dx else 34, lw=0.4, edgecolors="black", zorder=6)


def make_figure():
    plt = sv.mpl(7.0)
    g, rp, ad = load()
    fig, axs = plt.subplots(2, 4, figsize=FIG_SIZE, sharex=True, facecolor="white")
    for i, cache in enumerate(("empty", "disk")):
        for j, wl in enumerate(WLS):
            ax = axs[i][j]
            sv.style_ax(ax)
            draw_panel(ax, g, rp, ad, cache, wl)
            ax.set_xscale("log")
            ax.set_yscale("log")
            lo, hi = TICKS_LIM[cache]
            ax.set_ylim(lo / 1.15, hi * 1.15)
            from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator
            tk = TICKS_SHOWN[cache]
            ax.yaxis.set_major_locator(FixedLocator(tk))
            ax.yaxis.set_major_formatter(FixedFormatter([f"{t:g}" for t in tk]))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.set_xticks(NS)
            ax.set_xticklabels([str(n) if n < 1000 else f"{n // 1000}k" for n in NS])
            ax.minorticks_off()
            ax.grid(True, axis="x", color=sv.GRID, linewidth=0.4)
            if i == 0:
                ax.set_title(WL_TITLE[wl], fontsize=7.2, pad=2.5)
            if j == 0:
                ax.set_ylabel("Total time / Eager", labelpad=1.5)
            else:
                ax.tick_params(labelleft=True)
            if i == 1:
                ax.set_xlabel("Requests per process $N$", labelpad=1)
    fig.subplots_adjust(left=0.058, right=0.998, bottom=0.135, top=0.765, wspace=0.27, hspace=0.50)
    # row captions (fig coordinates, aligned to the left edge of the first column)
    for i, cache in enumerate(("empty", "disk")):
        bb = axs[i][0].get_position()
        fig.text(bb.x0 - 0.052, bb.y1 + (0.087 if i == 0 else 0.036), f"({'ab'[i]}) {ROW_TITLE[cache]}", fontsize=7.4,
                 fontweight="bold", ha="left", va="bottom")
    # y = 1 reference line labelled directly in every panel (instead of a legend entry)
    for i, row in enumerate(axs):                             # empty-cache row: left end (the curves end near 1 at the right); disk row: right end
        for ax in row:
            ax.annotate("eager", xy=(0.02 if i == 0 else 0.99, 1.0), xycoords=ax.get_yaxis_transform(), xytext=(0, 1.2), textcoords="offset points",
                        ha="left" if i == 0 else "right", va="bottom", fontsize=6.6, color=sv.INK2)
    # legend (4 x 2; same names as Fig. 2)
    from matplotlib.lines import Line2D
    H = []
    for k, lab in (("B1", "B1"), ("Ours", "Ours"), ("AOT", "AOT-all"), ("AOT-K", "AOT-K")):
        H.append(Line2D([], [], color=sv.METHOD_COLOR[k], marker=sv.METHOD_MARKER[k], ms=3.4, lw=1.0, mew=0, label=lab))
    H.append(Line2D([], [], color="0.4", lw=1.0, label="Sim., revised"))
    H.append(Line2D([], [], color="0.4", lw=0.7, ls=(0, (3, 1.6)), label="Sim., initial (disk)"))
    H.append(Line2D([], [], color="0.4", marker="o", mfc="none", mew=0.9, ms=3.8, lw=0, label="Real, disk"))
    H.append(Line2D([], [], color="0.4", marker="*", mfc="0.4", mec="black", mew=0.4, ms=6.5, lw=0,
                    label=r"Real, $10^4$ disk / $10^3$ empty"))
    fig.legend(handles=H, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.02), columnspacing=1.2, handletextpad=0.4,
               labelspacing=0.25, fontsize=6.6)
    return fig, axs


# ------------------------------------------------------------------------------------------------------------ check
def artist_arrays(axs):
    """(row, col) -> list of ('line'|'scatter', x, y) in drawing order; the horizontal reference line is skipped."""
    out = {}
    for i in range(2):
        for j in range(4):
            ax = axs[i][j]
            arr = []
            for ln in ax.lines:
                x, y = np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)
                if len(x) == 2 and np.allclose(y, 1.0) and np.allclose(x, [0, 1]):
                    continue
                arr.append(("line", x, y))
            for col in ax.collections:
                off = np.asarray(col.get_offsets(), float)
                arr.append(("scatter", off[:, 0], off[:, 1]))
            out[(i, j)] = arr
    return out


def original_arrays():
    """Run the ORIGINAL cmd_plot (page 2) into a scratch directory and read back its artists."""
    import matplotlib.backends.backend_pdf as bp
    import scripts.regime_fig_v2_S5 as R
    tmp = Path(tempfile.mkdtemp(prefix="regime_orig_", dir=None))
    shutil.copy(OUT_V2 / "regime_realpoints_add_S5.csv", tmp / "regime_realpoints_add_S5.csv")
    got = []
    orig = bp.PdfPages.savefig

    def cap(self, figure=None, **kw):
        got.append(figure)
        res = {}
        axs = np.array(figure.axes).reshape(2, 4)
        res.update(artist_arrays(axs))
        got[-1] = res
        return None

    bp.PdfPages.savefig = cap
    try:
        R.cmd_plot(None, tmp)
    finally:
        bp.PdfPages.savefig = orig
    shutil.rmtree(tmp, ignore_errors=True)
    return got[1]                                            # page 2


def run_check(axs) -> float:
    mine, ref = artist_arrays(axs), original_arrays()
    worst, n = 0.0, 0
    for key in ref:
        a, b = ref[key], mine[key]
        assert len(a) == len(b), f"panel {key}: {len(a)} original artists vs {len(b)} here"
        for (ka, xa, ya), (kb, xb, yb) in zip(a, b):
            assert ka == kb and len(xa) == len(xb), f"panel {key}: artist mismatch {ka}/{kb} {len(xa)}/{len(xb)}"
            worst = max(worst, float(np.max(np.abs(xa - xb))), float(np.max(np.abs(ya - yb))))
            n += 1
    print(f"CHECK fig_regime: {n} artists in 8 panels vs original page 2; max abs difference = {worst:.3g}")
    return worst


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="compare plotted arrays with the original script's")
    a = ap.parse_args(argv)
    fig, axs = make_figure()
    if a.check:
        run_check(axs)
    sv.save(fig, FIG_NAME)
    print("wrote", sv.FIG_DIR / f"{FIG_NAME}.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
