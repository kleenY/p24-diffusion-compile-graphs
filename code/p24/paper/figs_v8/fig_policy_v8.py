"""v8 re-render of the main policy figure (original: p24.reproduce_main_figure.draw_paper, called by p24.paper.build_all.fig1
-> paper/paper/figs/fig1_main.pdf).

Same data and series: results/S3/sim_eval/main_raw.csv through the original loaders R.load / R.ratio_table (workload W2, budget 'default',
policies R.DEFAULT_POLICIES), mean over seeds with min-max band, three cold-start tiers.  Full width 7.16 in.
    cd code; python -B -m p24.paper.figs_v8.fig_policy_v8 [--check]
--check runs the original draw_paper into a scratch directory and compares every plotted array.  CPU only.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "code"))

import numpy as np  # noqa: E402

from p24 import reproduce_main_figure as R  # noqa: E402
from p24.paper import style_v8 as sv  # noqa: E402
from p24.paper.build_all import FIG1_RAW  # noqa: E402

FIG_NAME = "fig_policy"
FIG_SIZE = (sv.FULL_W, 2.2)
WL = "W2"
TITLES = {"empty": "Empty caches", "disk": "Warm disk cache", "hot": "In-process warm"}
# policy -> (label, colour, marker, linestyle, marker edge width)
GREY = {"B3p": "#999999", "B3pp": "#666666", "B6p": "#b3b3b3", "B7": "#333333"}
STYLE = {
    "Ours": ("Ours", sv.METHOD_COLOR["Ours"], "D", "-"),
    "B1": ("Compile on first use (B1)†", sv.METHOD_COLOR["B1"], "s", "-"),
    "B3p": ("Recompile limit 8 (B3$'$)", GREY["B3p"], "^", "-"),
    "B3pp": ("Warm top-$k$ then lock (B3$''$)", GREY["B3pp"], "v", "-"),
    "B4": ("Capture on first use (B4)", sv.METHOD_COLOR["B4"], "P", "-"),
    "B5": ("LRU cache (B5)", sv.METHOD_COLOR["B5"], "X", "-"),
    "B6p": ("Pre-built top-$k$ shapes (B6$'$)", GREY["B6p"], "<", "-"),
    "B7": ("Offline knapsack (B7)", GREY["B7"], "x", (0, (3, 1.6))),
}


def make_figure():
    plt = sv.mpl(7.0)
    R.ANNOT["unvalidated"] = ["B1"]
    t = R.ratio_table(R.load(ROOT / FIG1_RAW, "default"))
    tw = t[t.workload == WL]
    policies = R.DEFAULT_POLICIES
    order = [p for p in policies if p in set(tw.variant)]
    fig, axes = plt.subplots(1, 3, figsize=FIG_SIZE, sharey=True, facecolor="white")
    handles, ymin, ymax = {}, 1.0, 1.0
    for ax, (cold, _) in zip(axes, R.PANELS):
        sv.style_ax(ax)
        ax.grid(True, axis="x", color=sv.GRID, linewidth=0.4)
        ax.set_xscale("log")
        sub = tw[tw.cold == cold]
        ax.axhline(1.0, color=sv.METHOD_COLOR["Eager"], linewidth=0.6, zorder=1)
        for p in order:
            s = sub[sub.variant == p].sort_values("N")
            if s.empty:
                continue
            lab, c, mk, ls = STYLE[p]
            if p != R.ORACLE and len(s) > 1:
                ax.fill_between(s.N, s.lo, s.hi, color=c, alpha=0.14, linewidth=0, zorder=2)
            (ln,) = ax.plot(s.N, s["mean"], color=c, linewidth=1.3 if p == "Ours" else 0.85, marker=mk, markersize=3.0, linestyle=ls,
                            zorder=4 if p == "Ours" else 3, markeredgewidth=0.7 if p == R.ORACLE else 0)
            handles[p] = ln
            ymin, ymax = min(ymin, float(s.lo.min())), max(ymax, float(s.hi.max()))
        ax.set_title("$\\mathbf{(%s)}$ %s" % ("abc"[list(axes).index(ax)], TITLES[cold]), loc="left", pad=2.5, fontsize=7.2)
        ns = sorted(tw.N.unique())
        ax.set_xticks(ns)
        ax.set_xticklabels([R.fmt_n(n) for n in ns])
        ax.minorticks_off()
        ax.set_xlabel("Requests per process $N$", labelpad=1)
    top = min(ymax, R.YCAP)
    pad = 0.04 * (top - ymin + 1e-9)
    axes[0].set_ylim(ymin - pad, top + pad)
    axes[0].set_ylabel("Total time / Eager", labelpad=1.5)
    fig.legend([handles[p] for p in order if p in handles], [STYLE[p][0] for p in order if p in handles], loc="upper center", ncol=4,
               bbox_to_anchor=(0.5, 1.035), columnspacing=1.4, handletextpad=0.5, labelspacing=0.3, handlelength=2.0, fontsize=6.6)
    fig.subplots_adjust(left=0.062, right=0.997, bottom=0.2, top=0.765, wspace=0.07)
    return fig, axes


# ------------------------------------------------------------------------------------------------------------ check
def artist_arrays(axes):
    out = []
    for ax in axes:
        lines, polys = [], []
        for ln in ax.lines:
            x, y = np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)
            if len(x) == 2 and np.allclose(y, 1.0) and np.allclose(x, [0, 1]):
                continue                                      # horizontal reference line
            lines.append((x, y))
        for col in ax.collections:
            v = np.concatenate([p.vertices for p in col.get_paths()])
            polys.append((v[:, 0], v[:, 1]))
        out.append((lines, polys))
    return out


def original_arrays():
    import matplotlib.figure as mf
    t = R.ratio_table(R.load(ROOT / FIG1_RAW, "default"))
    R.ANNOT["unvalidated"] = ["B1"]
    tmp = Path(tempfile.mkdtemp(prefix="policy_orig_", dir=None))
    got = {}
    orig = mf.Figure.savefig

    def cap(self, *a, **k):
        got["a"] = artist_arrays(self.axes)
        return orig(self, *a, **k)

    mf.Figure.savefig = cap
    try:
        R.draw_paper(t, WL, R.DEFAULT_POLICIES, tmp / "fig1_main.pdf")
    finally:
        mf.Figure.savefig = orig
    return got["a"]


def run_check(axes) -> float:
    mine, ref = artist_arrays(axes), original_arrays()
    worst, n = 0.0, 0
    for (la, pa), (lb, pb) in zip(ref, mine):
        assert len(la) == len(lb) and len(pa) == len(pb), (len(la), len(lb), len(pa), len(pb))
        for (xa, ya), (xb, yb) in zip(la + pa, lb + pb):
            assert len(xa) == len(xb)
            worst = max(worst, float(np.max(np.abs(xa - xb))), float(np.max(np.abs(ya - yb))))
            n += 1
    print(f"CHECK fig_policy: {n} line/band arrays in 3 panels vs original draw_paper; max abs difference = {worst:.3g}")
    return worst


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    fig, axes = make_figure()
    sv.save(fig, FIG_NAME)
    print("wrote", sv.FIG_DIR / f"{FIG_NAME}.pdf")
    if a.check:
        run_check(axes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
