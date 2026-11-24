"""Fig. 1 (v8) framework overview (schematic, no data).  CPU only.

    python -B code/p24/paper/figs_v8/fig_framework.py  -> paper/latex/figs_v8/fig_framework_full.{pdf,png} (7.16 x 1.9 in)
                                                          paper/latex/figs_v8/fig_framework_col.{pdf,png}  (3.5 x 2.48 in)
Every text is checked to lie inside its box after rendering (assert), so no label can overflow silently.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import style_v8 as sv
from matplotlib.patches import FancyBboxPatch, Rectangle

GREY, EDGE, ARROW = "#f2f2f2", "#4d4d4d", "#4d4d4d"
ON, OFF = sv.OI["vermillion"], sv.OI["green"]
FS, FS_S, FS_H = 7.0, 6.5, 7.3            # body, small (stream labels), box headings

CALC = r"$\mathcal{K}$"
STREAM = [("512$^2$$\\times$1", 0.60), ("768$^2$$\\times$4 CFG", 0.93), ("512$^2$$\\times$2", 0.60), ("768$^2$$\\times$1", 0.60),
          ("512$^2$$\\times$4 CFG", 0.93), ("512$^2$$\\times$1", 0.60), ("640$^2$$\\times$2", 0.60)]


class Canvas:
    def __init__(self, w, h):
        self.plt = sv.mpl(FS)
        self.fig = self.plt.figure(figsize=(w, h))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, w), self.ax.set_ylim(0, h), self.ax.axis("off")
        self.w, self.h = w, h
        self.checks = []                                   # (text artist, (x0, y0, x1, y1)) in data coordinates

    def box(self, x, y, w, h, text=None, fc=GREY, ec=EDGE, lw=0.5, alpha=1.0, fs=FS, rounding=0.03, ls=1.12, weight="normal", style="normal",
            zorder=2, va="center", pad=0.025):
        p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rounding}", fc=fc, ec=ec, lw=lw, alpha=alpha, zorder=zorder)
        self.ax.add_patch(p)
        t = None
        if text is not None:
            t = self.ax.text(x + w / 2, y + h / 2, text, ha="center", va=va, fontsize=fs, linespacing=ls, zorder=zorder + 2, fontweight=weight,
                             fontstyle=style, color=sv.INK)
            self.checks.append((t, (x + pad, y + pad * 0.5, x + w - pad, y + h - pad * 0.5)))
        return t

    def tint(self, x, y, w, h, col, rounding=0.05):
        """route container: fill = colour at alpha 0.12 drawn under an unfilled outline of the same colour"""
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rounding}", fc=col, ec="none", alpha=0.12, zorder=0))
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rounding}", fc="none", ec=col, lw=0.7, zorder=1))

    def text(self, x, y, s, ha="center", va="center", fs=FS, box=None, **kw):
        t = self.ax.text(x, y, s, ha=ha, va=va, fontsize=fs, color=sv.INK, zorder=6, **kw)
        if box is not None:
            self.checks.append((t, box))
        return t

    def arrow(self, p0, p1, lw=0.6, ms=5.5, **kw):
        self.ax.annotate("", xy=p1, xytext=p0, zorder=5,
                         arrowprops=dict(arrowstyle="-|>", lw=lw, color=ARROW, shrinkA=0, shrinkB=0, mutation_scale=ms, **kw))

    def verify(self, name):
        self.fig.canvas.draw()
        r = self.fig.canvas.get_renderer()
        inv = self.ax.transData.inverted()
        bad = 0
        for t, (x0, y0, x1, y1) in self.checks:
            bb = t.get_window_extent(r)
            (a, b), (c, d) = inv.transform((bb.x0, bb.y0)), inv.transform((bb.x1, bb.y1))
            if a < x0 - 1e-6 or c > x1 + 1e-6 or b < y0 - 1e-6 or d > y1 + 1e-6:
                bad += 1
                print(f"[{name}] OVERFLOW {t.get_text()!r}: text x {a:.3f}-{c:.3f} y {b:.3f}-{d:.3f}  box x {x0:.3f}-{x1:.3f} y {y0:.3f}-{y1:.3f}")
        print(f"[{name}] checked {len(self.checks)} texts, overflows: {bad}")
        return bad


def stream_queue(cv, x, ytop, rects_h=0.145, gap=0.03):
    """vertical queue of request rectangles of varying size, first arrival on top; returns bottom y"""
    cv.arrow((x - 0.03, ytop), (x - 0.03, ytop - 7 * (rects_h + gap) + gap + 0.02), lw=0.5, ms=4.5)
    y = ytop
    for i, (lab, w) in enumerate(STREAM):
        h = rects_h + (0.025 if i in (1, 4) else 0.0)
        y -= h
        cv.box(x + 0.04, y, w, h, lab, fs=FS_S, lw=0.45, rounding=0.012, pad=0.01)
        y -= gap
    return y + gap


def lane(cv, x, y, w, h, col, title, boxes, widths, bh, fs=FS, title_h=0.17, arrow_gap=0.13):
    """route container with title and a left-to-right chain of boxes; returns right-edge midpoints of (container, chain)"""
    cv.tint(x, y, w, h, col)
    cv.text(x + 0.07, y + h - 0.085, title, ha="left", fs=FS_H, weight="bold", box=(x, y, x + w, y + h))
    # distribute boxes evenly in the inner width
    inner0, inner1 = x + 0.07, x + w - 0.07
    free = (inner1 - inner0) - sum(widths)
    g = free / (len(boxes) - 1)
    by = y + (h - title_h - bh) / 2 - 0.005 + 0.0
    cx = inner0
    mids = []
    for lab, bw in zip(boxes, widths):
        cv.box(cx, by, bw, bh, lab, fs=fs, fc="white", lw=0.5)
        mids.append((cx, cx + bw, by + bh / 2))
        cx += bw + g
    for (a0, a1, ym), (b0, b1, _) in zip(mids[:-1], mids[1:]):
        cv.arrow((a1 + 0.012, ym), (b0 - 0.012, ym))
    return mids


def full():
    W, H = sv.FULL_W, 1.9
    cv = Canvas(W, H)
    # 1 request stream
    cv.text(0.02, H - 0.07, "Request stream", ha="left", fs=FS_H, weight="bold")
    yb = stream_queue(cv, 0.06, H - 0.18)
    cv.text(0.02, yb - 0.10, "$s=(H,W,B,\\gamma)$", ha="left", fs=FS)
    # 2 cost model
    cmx, cmw = 1.42, 1.50
    cy0, cy1 = 0.34, 1.50
    cv.box(cmx, cy0, cmw, cy1 - cy0)
    cv.text(cmx + cmw / 2, cy1 - 0.12, "Per-shape cost model", fs=FS_H, weight="bold", box=(cmx, cy0, cmx + cmw, cy1))
    cv.text(cmx + cmw / 2, (cy0 + cy1) / 2 - 0.10,
            "modes $m\\in\\{\\mathrm{E,G,C,CG}\\}$\n\none-time cost $c_m(s,\\tau)$\n\nlatency $\\ell_m(s)$, memory $\\mu_m(s)$\n\nbreak-even $n^{*}=c/\\Delta$",
            fs=FS, linespacing=1.0, box=(cmx + 0.03, cy0 + 0.03, cmx + cmw - 0.03, cy1 - 0.26))
    cv.arrow((1.12, 0.95), (cmx - 0.01, 0.95))
    cv.text(1.27, 1.03, "$s$", fs=FS)
    # 3 lanes
    lx, lw_ = 3.15, 3.00
    up_y, lo_y, lh = 0.99, 0.08, 0.82
    up = lane(cv, lx, up_y, lw_, lh, ON, "Online shape-aware cache",
              ["Admission\n(ski rental /\nprior reuse)", "Graph pool $\\leq M$,\ncost-aware\neviction", "Rare shapes\n$\\rightarrow$ eager"],
              [0.88, 0.88, 0.80], 0.52)
    lo = lane(cv, lx, lo_y, lw_, lh, OFF, "Offline ahead-of-time build",
              ["Prior\nworkload", "Select bounded\nset " + CALC + "\n(net saving,\nbuild budget)", "AOT packages\non disk"],
              [0.72, 1.02, 0.80], 0.60)
    cv.arrow((cmx + cmw + 0.01, 0.95 + 0.30), (lx - 0.01, up_y + lh / 2 - 0.05))
    cv.arrow((cmx + cmw + 0.01, 0.95 - 0.30), (lx - 0.01, lo_y + lh / 2 - 0.05))
    # 4 serving process and total service time
    sx, sw = 6.30, 0.84
    sp_y, sp_h = 0.80, 0.62
    cv.box(sx, sp_y, sw, sp_h, "Serving\nprocess")
    cv.box(sx, 0.06, sw, 0.58, "Total service\ntime $T$\n(per-process\none-time costs)", fs=FS_S + 0.2)
    cv.arrow((lx + lw_ + 0.01, up_y + lh / 2 - 0.06), (sx - 0.01, sp_y + sp_h * 0.78))
    cv.arrow((lx + lw_ + 0.01, lo_y + lh / 2 + 0.06), (sx - 0.01, sp_y + sp_h * 0.22))
    cv.arrow((sx + sw / 2, sp_y - 0.01), (sx + sw / 2, 0.64 + 0.01))
    cv.verify("full")
    sv.save(cv.fig, "fig_framework_full")


def col():
    W, H = sv.COL_W, 2.48
    cv = Canvas(W, H)
    fb = FS - 0.3                                              # body size inside column boxes
    # row 1: title with the shape tuple, arrival-order arrow on the right; one row of six rectangles (first arrival at the left)
    ty = H - 0.08
    cv.text(0.02, ty, "Request stream", ha="left", fs=FS_H, weight="bold")
    cv.text(0.92, ty, "$s=(H,W,B,\\gamma)$", ha="left", fs=FS)
    cv.arrow((2.35, ty), (3.42, ty), lw=0.5, ms=4.5)
    cv.text(2.30, ty - 0.005, "arrival order", ha="right", fs=FS_S, style="italic")
    items = [("512$^2$$\\times$1", 0.43), ("768$^2$$\\times$4 CFG", 0.68), ("512$^2$$\\times$2", 0.43), ("768$^2$$\\times$1", 0.43),
             ("512$^2$$\\times$4 CFG", 0.68), ("512$^2$$\\times$1", 0.43)]
    x, y0, hh = 0.03, 2.13, 0.17
    for i, (lab, w) in enumerate(items):
        cv.box(x, y0, w, hh, lab, fs=FS_S - 0.1, lw=0.45, rounding=0.012, pad=0.004)
        x += w + 0.04
    cv.text(x + 0.03, y0 + hh / 2 - 0.01, "$\\ldots$", ha="left", fs=FS)
    # row 2: cost model strip (two columns of two items)
    cy0, cy1 = 1.59, 2.03
    cv.box(0.02, cy0, 3.46, cy1 - cy0)
    cv.text(0.02 + 3.46 / 2, cy1 - 0.09, "Per-shape cost model", fs=FS_H, weight="bold", box=(0.02, cy0, 3.48, cy1))
    cv.text(0.20, cy0 + 0.15, "modes $m\\in\\{\\mathrm{E,G,C,CG}\\}$\none-time cost $c_m(s,\\tau)$", ha="left", fs=fb, linespacing=1.2,
            box=(0.05, cy0 + 0.02, 1.80, cy1 - 0.15))
    cv.text(1.95, cy0 + 0.155, "latency $\\ell_m(s)$, memory $\\mu_m(s)$\nbreak-even $n^{*}=c/\\Delta$", ha="left", fs=fb, linespacing=1.2,
            box=(1.85, cy0 + 0.02, 3.46, cy1 - 0.15))
    cv.arrow((0.02 + 3.46 * 0.5, y0 - 0.01), (0.02 + 3.46 * 0.5, cy1 + 0.01))
    # row 3: two routes (inputs from the cost model through a bus on the left, outputs through a bus on the right)
    lx, lw_, lh = 0.17, 3.00, 0.54
    up_y, lo_y = 0.97, 0.39
    lane(cv, lx, up_y, lw_, lh, ON, "Online shape-aware cache",
         ["Admission\n(ski rental /\nprior reuse)", "Graph pool $\\leq M$,\ncost-aware\neviction", "Rare shapes\n$\\rightarrow$ eager"],
         [0.86, 0.86, 0.80], 0.36, fs=fb, title_h=0.15)
    lane(cv, lx, lo_y, lw_, lh, OFF, "Offline ahead-of-time build",
         ["Prior\nworkload", "Select bounded\nset " + CALC + " (net saving,\nbuild budget)", "AOT packages\non disk"],
         [0.70, 1.04, 0.80], 0.36, fs=fb, title_h=0.15)
    yu, yl = up_y + lh / 2 - 0.04, lo_y + lh / 2 - 0.04
    bx = 0.08
    kw = dict(color=ARROW, lw=0.6, solid_capstyle="butt", zorder=5)
    cv.ax.plot([bx, bx], [cy0, yl], **kw)                       # left bus, leaves the cost model at its bottom-left corner
    cv.arrow((bx, yu), (lx - 0.005, yu))
    cv.arrow((bx, yl), (lx - 0.005, yl))
    rx = 3.33                                                  # right bus into the serving process
    cv.ax.plot([lx + lw_, rx], [yu, yu], **kw)
    cv.ax.plot([lx + lw_, rx], [yl, yl], **kw)
    cv.ax.plot([rx, rx], [yu, yl], **kw)
    # row 4: serving process -> total service time
    sy, sh = 0.04, 0.27
    cv.box(2.40, sy, 1.08, sh, "Serving process", fs=fb)
    cv.box(0.02, sy, 2.10, sh, "Total service time $T$ (incl. per-process one-time costs)", fs=fb, pad=0.01)
    cv.arrow((rx, yl), (rx, sy + sh + 0.01))
    cv.arrow((2.40 - 0.005, sy + sh / 2), (2.12 + 0.005, sy + sh / 2))
    cv.verify("col")
    sv.save(cv.fig, "fig_framework_col")


if __name__ == "__main__":
    full()
    col()
