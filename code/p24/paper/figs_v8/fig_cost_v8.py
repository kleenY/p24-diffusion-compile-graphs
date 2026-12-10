"""v8 re-render of the two-panel cost figure (original: code/p24/paper/fig_cost_v2.py -> paper/paper/figs/fig2_r_cost_v2.pdf).

Same data through the original loaders (fig_cost.r_points, fig_cost_v2.stack_points; results/S2/cost_table/merged/cost_table.csv):
  (a) steady-state saving r versus the eager latency of the shape (26 shapes; capture and compile+capture; conservative CI bars),
  (b) one-time cost of the first compile+capture request, stacked by component, 3 shapes x {empty, disk} caches.
Column width 3.5 in.     cd code; python -B -m p24.paper.figs_v8.fig_cost_v8 [--check]
--check compares every plotted array with the original's (the original figure function is re-run into a scratch directory).  CPU only.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "code"))

import numpy as np  # noqa: E402

from p24.paper import style_v8 as sv  # noqa: E402
from p24.paper.fig_cost import r_points  # noqa: E402
from p24.paper.fig_cost_v2 import SHAPES, stack_points  # noqa: E402

FIG_NAME = "fig_cost"
FIG_SIZE = (sv.COL_W, 1.95)
ARMS = [("G1", "Capture (G)", sv.METHOD_COLOR["B4"], "o"), ("C1+G1", "Compile + capture (CG)", sv.METHOD_COLOR["B1"], "s")]
COMP_COL = [sv.OI["sky"], sv.OI["blue"], sv.OI["yellow"]]
COMP_LAB = ["Text encoder", "UNet", "VAE"]
OTHER_COL, OTHER_LAB = "#BBBBBB", "Other"
SHAPE_LAB = ["512$^2$\nB1", "768$^2$\nB1", "512$^2$\nB4+CFG"]


def make_figure():
    plt = sv.mpl(6.8)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=FIG_SIZE, facecolor="white", gridspec_kw={"width_ratios": [1.0, 0.95]})
    # ---- (a)
    sv.style_ax(ax)
    pts = r_points()
    for arm, label, col, mk in ARMS:
        p = [d for d in pts if d["arm"] == arm]
        x = [d["e0_ms"] for d in p]
        y = [100 * d["r"] for d in p]
        err = [[100 * (d["r"] - d["r_lo"]) for d in p], [100 * (d["r_hi"] - d["r"]) for d in p]]
        ax.errorbar(x, y, yerr=err, fmt=mk, color=col, ms=2.5, mew=0, elinewidth=0.5, capsize=0, label=label, zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("Eager steady latency (ms)", labelpad=1)
    ax.set_ylabel("Steady-state saving $r$ (%)", labelpad=1.5)
    ax.set_ylim(0, 36)
    ax.minorticks_off()
    ax.set_xticks([50, 100, 200, 500, 1000])
    ax.set_xticklabels(["50", "100", "200", "500", "1000"])
    from matplotlib.lines import Line2D
    ax.legend([Line2D([], [], color=c, marker=m, ms=2.8, lw=0, mew=0) for _, _, c, m in ARMS], [l for _, l, _, _ in ARMS],
              loc="upper right", handletextpad=0.2, borderaxespad=0.1, fontsize=6.0, labelspacing=0.2, handlelength=1.0)
    sv.panel_label(ax, "(a)", x=-0.27)
    # ---- (b)
    sv.style_ax(bx)
    bx.grid(False, axis="x")
    sp = stack_points()
    xs, xt, xl = [], [], []
    for i, d in enumerate(sp):
        x = (i // 2) * 2.9 + (i % 2) * 1.12
        xs.append(x)
        bot = 0.0
        for j, col in enumerate(COMP_COL):
            bx.bar(x, d["parts"][j], 0.9, bottom=bot, color=col, edgecolor="white", linewidth=0.3, zorder=3)
            bot += d["parts"][j]
        bx.bar(x, d["other"], 0.9, bottom=bot, color=OTHER_COL, edgecolor="white", linewidth=0.3, zorder=3)
        bx.text(x, d["first"] + 0.8, f"{d['first']:.0f}", ha="center", va="bottom", fontsize=6.8, color=sv.INK2)
        xt.append(x)
        xl.append(d["tier"] if i % 2 == 0 else "\n" + d["tier"])      # "empty" and "disk" on two staggered rows (6.5 pt labels are wider than the bar pitch)
    bx.set_xticks(xt)
    bx.set_xticklabels(xl, fontsize=6.5)
    bx.tick_params(axis="x", length=0, pad=1.2)
    for k, lab in enumerate(SHAPE_LAB):
        bx.text(k * 2.9 + 0.56, -0.215, lab, transform=bx.get_xaxis_transform(), ha="center", va="top", fontsize=6.8, color=sv.INK, linespacing=1.0)
    bx.set_ylabel("First CG request (s)", labelpad=1.5)
    bx.set_ylim(0, 62)
    bx.set_xlim(-0.7, 2 * 2.9 + 1.9)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="white", linewidth=0.3) for c in COMP_COL + [OTHER_COL]]
    bx.legend(handles, COMP_LAB + [OTHER_LAB], loc="upper left", frameon=False, ncol=2, fontsize=6.5, handletextpad=0.3, borderaxespad=0.0,
              columnspacing=0.6, labelspacing=0.2, handlelength=0.9, bbox_to_anchor=(0.0, 1.03))
    sv.panel_label(bx, "(b)", x=-0.27)
    fig.subplots_adjust(left=0.105, right=0.995, bottom=0.315, top=0.97, wspace=0.40)
    return fig, ax, bx


# ------------------------------------------------------------------------------------------------------------ check
def run_check(ax, bx) -> float:
    import matplotlib.pyplot as plt
    from p24.paper import fig_cost_v2 as O
    tmp = Path(tempfile.mkdtemp(prefix="cost_orig_", dir=None))
    # original figure: collect its artists by re-running fig2_two_panel (writes only into tmp) and reading the live figure
    seen = {}
    orig_save = O.st.save_pdf

    def grab(fig, out, *a, **k):
        seen["axes"] = list(fig.axes)
        return orig_save(fig, out, *a, **k)

    O.st.save_pdf = grab
    try:
        O.fig2_two_panel(tmp / "fig2_r_cost_v2.pdf")
    finally:
        O.st.save_pdf = orig_save
    oa, ob = seen["axes"]
    worst, n = 0.0, 0
    # (a): errorbar containers = (data line, caplines, barlinecollections)
    def a_arrays(a):
        out = []
        for ln in a.lines:
            out.append((np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)))
        for col in a.collections:
            out.append((np.zeros(0), np.concatenate([np.asarray(s)[:, 1] for s in col.get_segments()])))
        return out
    A, B = a_arrays(oa), a_arrays(ax)
    assert len(A) == len(B), (len(A), len(B))
    for (xa, ya), (xb, yb) in zip(A, B):
        assert len(xa) == len(xb) and len(ya) == len(yb)
        worst = max(worst, float(np.max(np.abs(xa - xb))) if len(xa) else 0.0, float(np.max(np.abs(ya - yb))))
        n += 1
    # (b): bar rectangles (x, bottom, height) in order
    def b_arrays(b):
        return np.array([[p.get_x() + p.get_width() / 2, p.get_y(), p.get_height()] for p in b.patches if p.get_width() > 0], float)
    RA, RB = b_arrays(ob), b_arrays(bx)
    assert RA.shape == RB.shape, (RA.shape, RB.shape)
    worst = max(worst, float(np.max(np.abs(RA - RB))))
    n += len(RA)
    plt.close("all")
    print(f"CHECK fig_cost: (a) {len(A)} line/segment arrays + (b) {len(RA)} stacked bar segments vs original fig2_two_panel; max abs difference = {worst:.3g}")
    return worst


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    fig, ax, bx = make_figure()
    sv.save(fig, FIG_NAME)
    print("wrote", sv.FIG_DIR / f"{FIG_NAME}.pdf")
    if a.check:                                               # after saving: the original code resets rcParams / closes figures
        run_check(ax, bx)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
