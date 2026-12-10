"""v8 re-render of the kernel-time breakdown (original: scripts/ceiling_S4X.py `figure`, results/S4X/ceiling/fig_kernel_breakdown.pdf).

Data: results/S4X/ceiling/kernel_breakdown.csv (gpu_ms_per_req by category; the original builds the same numbers from the Nsight traces in
kernel_breakdown()).  The three vendor-library classes of the original (conv, gemm, attention) are summed into 'large operators' (the
BIG set of ceiling_S4X.py); the other classes are as in the original.  One column-width panel; eager (E) / capture (G) / compile (C) per
shape; only the traces that exist are drawn (no compile trace at 256^2 and 768^2 B4).
    Bar height = kernel time as % of the eager total of the same shape; the bar label is the absolute kernel time (ms per request).
    cd code; python -B -m p24.paper.figs_v8.fig_kernels_v8 [--check]
--check compares the plotted stack heights with the original script's summ (kernel_breakdown() is re-run on the traces with its output
redirected to a scratch directory, so no original file is touched; skipped with a note if the traces are not present).  CPU only.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "code"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from p24.paper import style_v8 as sv  # noqa: E402

CSV = ROOT / "results/S4X/ceiling/kernel_breakdown.csv"
FIG_NAME = "fig_kernels"
FIG_SIZE = (sv.COL_W, 2.25)
ARM_OF = {"E": "E0", "G": "G1", "C": "C1"}                    # mode letter -> arm name in the CSV
SHAPES = [((256, 1, 0), "256$^2$\nB1"), ((512, 1, 0), "512$^2$\nB1"), ((512, 1, 1), "512$^2$\nB1+CFG"), ((768, 4, 1), "768$^2$\nB4+CFG")]
# class -> (original categories summed, label, face colour, hatch)
HATCH_COL = {"elem": "#006b4c", "other": "#808080"}
CLASSES = [("large", ("conv", "gemm", "attention"), "Large operators", "#BBBBBB", None),
           ("layout", ("layout_convert",), "Layout conversion", sv.OI["orange"], None),
           ("norm", ("norm_reduce",), "Normalization", sv.OI["sky"], None),
           ("elem", ("elementwise_copy",), "Element-wise / copy", sv.OI["green"], "////"),
           ("triton", ("triton_fused",), "Triton-fused", sv.OI["blue"], None),
           ("other", ("other",), "Other", "#555555", None)]          # solid dark grey (was white with light "xxxx" hatching: too faint for a 1-2 % slice)


def load_summ():
    """(arm, H, B, cfg) -> {category: ms per request} from the CSV (same values the original plots)."""
    d = pd.read_csv(CSV)
    out = {}
    for (arm, h, b, cfg), g in d.groupby(["arm", "H", "B", "cfg"]):
        out[(arm, int(h), int(b), int(cfg))] = dict(zip(g.category, g.gpu_ms_per_req))
    return out


def stacks(summ):
    """list of dict(x, mode, shape_idx, total, parts{class: ms}) for the bars that exist."""
    bars, x = [], 0.0
    pos = {}
    for si, ((h, b, cfg), _) in enumerate(SHAPES):
        for mi, m in enumerate("EGC"):
            k = (ARM_OF[m], h, b, cfg)
            if k not in summ:
                continue
            s = summ[k]
            parts = {c: sum(s[o] for o in orig) for c, orig, *_ in CLASSES}
            bars.append(dict(x=si * 3.6 + mi, mode=m, shape=si, key=k, parts=parts, total=sum(s.values())))
    for b in bars:                                            # height unit: percent of the eager total of the same shape
        ref = next(o["total"] for o in bars if o["shape"] == b["shape"] and o["mode"] == "E")
        b["pct"] = {c: 100 * v / ref for c, v in b["parts"].items()}
        b["ref_ms"] = ref
    return bars


def make_figure():
    plt = sv.mpl(7.0)
    plt.rcParams["hatch.linewidth"] = 0.45
    summ = load_summ()
    bars = stacks(summ)
    fig, ax = plt.subplots(figsize=FIG_SIZE, facecolor="white")
    sv.style_ax(ax)
    ax.grid(False, axis="x")
    for b in bars:
        bot = 0.0
        for c, orig, lab, col, hatch in CLASSES:
            v = b["pct"][c]
            ax.bar(b["x"], v, 0.82, bottom=bot, color=col, edgecolor=HATCH_COL.get(c, "white"), linewidth=0.3,
                   hatch=hatch, zorder=3)
            bot += v
        ax.text(b["x"], bot + 1.2, f"{b['total']:.0f}", ha="center", va="bottom", fontsize=6.2, color=sv.INK2)
    ax.set_xticks([b["x"] for b in bars])
    ax.set_xticklabels([b["mode"] for b in bars], fontsize=6.6)
    ax.tick_params(axis="x", length=0, pad=1.5)
    for si, (_, lab) in enumerate(SHAPES):
        xs = [b["x"] for b in bars if b["shape"] == si]
        ax.text(np.mean(xs), -0.115, lab, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6.6, color=sv.INK, linespacing=1.0)
    ax.set_ylabel("Kernel time (% of eager)", labelpad=2)
    ax.set_ylim(0, 150)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlim(-0.7, 3 * 3.6 + 2.7)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=col, edgecolor=HATCH_COL.get(c, "white"), hatch=hatch, linewidth=0.3)
               for c, _, _, col, hatch in CLASSES]
    ax.legend(handles, [c[2] for c in CLASSES], loc="upper left", ncol=2, fontsize=6.3, handlelength=1.2, handletextpad=0.4,
              columnspacing=1.0, labelspacing=0.25, borderaxespad=0.1, bbox_to_anchor=(0.0, 1.03))
    fig.subplots_adjust(left=0.135, right=0.995, bottom=0.2, top=0.985)
    return fig, ax, bars


def plotted_arrays(bars):
    """{(arm, H, B, cfg): {original category -> ms}} is not recoverable from merged classes; compare class sums and totals."""
    return {b["key"]: dict(b["parts"], total=b["total"]) for b in bars}


def run_check(bars) -> float:
    import importlib
    C = importlib.import_module("scripts.ceiling_S4X")
    ref = None
    tmp = Path(tempfile.mkdtemp(prefix="kern_orig_", dir=None))
    old = C.OUT
    try:
        C.OUT = tmp                                           # kernel_breakdown() writes its CSV to OUT: keep originals untouched
        _, ref, _ = C.kernel_breakdown()
        src = "re-run of ceiling_S4X.kernel_breakdown() on the Nsight traces"
    except Exception as e:                                    # traces absent -> compare with the CSV the original wrote
        src = f"traces not available ({type(e).__name__}); compared with kernel_breakdown.csv only"
        ref = load_summ()
    finally:
        C.OUT = old
    worst, n = 0.0, 0
    for b in bars:
        r = ref[b["key"]]
        for c, orig, *_ in CLASSES:
            worst = max(worst, abs(b["parts"][c] - sum(r[o] for o in orig)))
        rt = r["total_ms"] if "total_ms" in r else sum(r.values())
        worst = max(worst, abs(b["total"] - rt))
        worst = max(worst, max(abs(b["pct"][c] * b["ref_ms"] / 100 - sum(r[o] for o in orig)) for c, orig, *_ in CLASSES))   # plotted heights (%) -> ms
        n += 1
    print(f"CHECK fig_kernels: {n} bars x 6 classes + totals vs original ({src}); max abs difference = {worst:.3g} ms")
    return worst


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    fig, ax, bars = make_figure()
    if a.check:
        run_check(bars)
    sv.save(fig, FIG_NAME)
    print("wrote", sv.FIG_DIR / f"{FIG_NAME}.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
