"""Fig. 1 (v9) framework overview, single column (3.5 in wide).  Schematic, no data.  CPU only.

    python -B -m p24.paper.figs_v8.fig_framework [outdir]  -> fig_framework_col.{pdf,png} (default outdir: style_v8.FIG_DIR)
Content follows Sec. III of main_v8.tex exactly; every text is checked to lie inside its box after rendering.
v9b (2026-12-08): height 2.46 -> 2.06 in (compact request-stream row, tighter boxes), online panel renamed
"Online bucket cache (Ours)"; only the main layout is rendered (alt() kept but not called).
Colours: online route = 'Ours' (Okabe-Ito vermillion), offline route = 'AOT' (Okabe-Ito green), shared parts = neutral slate.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("SOURCE_DATE_EPOCH", "1700000000")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import style_v8 as sv                                                   # noqa: E402
from matplotlib.colors import to_rgb                                    # noqa: E402
from matplotlib.patches import Arc, Circle, Ellipse, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

ON, OFF = sv.OI["vermillion"], sv.OI["green"]
SLATE, INK, INK2 = "#34495e", sv.INK, "#4d4d4d"
FS_H, FS, FS_S = 7.3, 6.8, 6.5               # headings, body, smallest (never below 6.5 pt)
W = sv.COL_W
H = 2.06                                     # v9b 2026-12-08: was 2.46 in (v9a); compact stream row and boxes for the 4-page body
SHADOW = (0.014, -0.014)


def mix(c, a):
    """blend colour c with white; a = share of the colour"""
    r = to_rgb(c)
    return tuple(1 - a * (1 - x) for x in r)


class Canvas:
    def __init__(self, w, h):
        self.plt = sv.mpl(FS)
        self.plt.rcParams.update({"savefig.bbox": None})
        self.fig = self.plt.figure(figsize=(w, h))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, w), self.ax.set_ylim(0, h), self.ax.axis("off")
        self.checks = []

    # ---------------------------------------------------------------- primitives
    def rbox(self, x, y, w, h, fc="white", ec=INK2, lw=0.5, r=0.035, z=2, shadow=False, alpha=1.0, ls="-"):
        if shadow:
            self.ax.add_patch(FancyBboxPatch((x + SHADOW[0], y + SHADOW[1]), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                             fc="#000000", ec="none", alpha=0.13, zorder=z - 0.5))
        p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z, alpha=alpha,
                           linestyle=ls)
        self.ax.add_patch(p)
        return p

    def panel(self, x, y, w, h, col, title, th=0.16, r=0.05, fs=FS_H, body=0.09, sub=None):
        """tinted panel with a solid header band clipped to the rounded outline"""
        self.ax.add_patch(FancyBboxPatch((x + SHADOW[0], y + SHADOW[1]), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                         fc="#000000", ec="none", alpha=0.13, zorder=0.5))
        p = self.rbox(x, y, w, h, fc=mix(col, body), ec=col, lw=0.8, r=r, z=1)
        band = Rectangle((x, y + h - th), w, th, fc=col, ec="none", zorder=1.2)
        self.ax.add_patch(band)
        band.set_clip_path(p)
        t = self.ax.text(x + 0.07, y + h - th / 2, title, ha="left", va="center", fontsize=fs, fontweight="bold", color="white", zorder=6)
        self.checks.append((t, (x, y + h - th, x + w, y + h)))
        if sub is not None:
            s = self.ax.text(x + w - 0.06, y + h - th / 2, sub, ha="right", va="center", fontsize=FS_S, color="white", zorder=6)
            self.checks.append((s, (x, y + h - th, x + w, y + h)))
        return p

    def text(self, x, y, s, ha="center", va="center", fs=FS, box=None, color=INK, **kw):
        t = self.ax.text(x, y, s, ha=ha, va=va, fontsize=fs, color=color, zorder=6, **kw)
        if box is not None:
            self.checks.append((t, box))
        return t

    def arrow(self, p0, p1, col=INK2, lw=0.8, ms=6.0, z=5, **kw):
        self.ax.annotate("", xy=p1, xytext=p0, zorder=z,
                         arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22", lw=lw, color=col, shrinkA=0, shrinkB=0,
                                         mutation_scale=ms, joinstyle="miter", **kw))

    def line(self, xs, ys, col=INK2, lw=0.8, z=5, **kw):
        self.ax.plot(xs, ys, color=col, lw=lw, zorder=z, solid_capstyle="butt", solid_joinstyle="miter", **kw)

    # ---------------------------------------------------------------- pictograms (sizes in inches)
    def req_stack(self, x, y, side, b, cfg=False):
        """B stacked image cards of side ~H (front card bottom-left at (x, y)); CFG drawn as a doubled outline"""
        d = 0.022
        for i in reversed(range(b)):
            xx, yy = x + i * d, y + i * d
            self.rbox(xx, yy, side, side, fc="white" if i == 0 else "#eceff1", ec="#6b7b8a", lw=0.45, r=0.014, z=3 + (b - i) * 0.01,
                      shadow=(i == b - 1))
        # tiny landscape on the front card: sky band, sun, mountain
        z = 3.2
        self.ax.add_patch(Rectangle((x + 0.012, y + 0.012), side - 0.024, side - 0.024, fc=mix(sv.OI["sky"], 0.28), ec="none", zorder=z))
        self.ax.add_patch(Circle((x + side * 0.70, y + side * 0.68), side * 0.10, fc=sv.OI["yellow"], ec="none", zorder=z + 0.01))
        self.ax.add_patch(Polygon([(x + 0.012, y + 0.012), (x + side * 0.42, y + side * 0.62), (x + side * 0.70, y + side * 0.30),
                                   (x + side * 0.85, y + side * 0.42), (x + side - 0.012, y + 0.15 * side), (x + side - 0.012, y + 0.012)],
                                  closed=True, fc=mix(sv.OI["green"], 0.55), ec="none", zorder=z + 0.02))
        if cfg:
            self.rbox(x - 0.012, y - 0.012, side + 0.024, side + 0.024, fc="none", ec=INK2, lw=0.45, r=0.02, z=z + 0.1, ls=(0, (1.5, 1.0)))

    def gpu(self, cx, cy, s=0.20, col="white", ec=SLATE):
        """chip with pins"""
        x, y = cx - s / 2, cy - s / 2
        for k in range(4):
            px = x + s * (0.18 + 0.215 * k)
            self.line([px, px], [y - 0.03, y + s + 0.03], col=ec, lw=0.7, z=6)
            py = y + s * (0.18 + 0.215 * k)
            self.line([x - 0.03, x + s + 0.03], [py, py], col=ec, lw=0.7, z=6)
        self.rbox(x, y, s, s, fc=col, ec=ec, lw=0.7, r=0.02, z=6.5)
        self.rbox(x + s * 0.27, y + s * 0.27, s * 0.46, s * 0.46, fc=ec, ec=ec, lw=0.4, r=0.01, z=6.6)

    def stopwatch(self, cx, cy, r=0.085, ec=SLATE, fc="white"):
        self.ax.add_patch(Rectangle((cx - 0.018, cy + r - 0.004), 0.036, 0.03, fc=ec, ec="none", zorder=6.4))
        self.ax.add_patch(Circle((cx, cy), r, fc=fc, ec=ec, lw=0.9, zorder=6.5))
        self.line([cx, cx], [cy, cy + r * 0.68], col=ec, lw=0.9, z=6.6)
        self.line([cx, cx + r * 0.5], [cy, cy - r * 0.18], col=ec, lw=0.9, z=6.6)

    def ico_breakeven(self, x, y, w, h, col):
        """cumulative forgone saving k*Delta (rising line) meets the one-time cost c (dashed level): ski-rental rule"""
        self.line([x, x, x + w], [y + h, y, y], col=INK2, lw=0.55, z=6)
        self.line([x, x + w], [y + 0.62 * h, y + 0.62 * h], col=INK2, lw=0.6, z=6, ls=(0, (2, 1.2)))
        self.line([x, x + w * 0.95], [y, y + 0.95 * h], col=col, lw=1.1, z=6.2)
        self.ax.add_patch(Circle((x + 0.62 * w, y + 0.62 * h), 0.016, fc=col, ec="white", lw=0.4, zorder=6.4))

    def ico_pool(self, x, y, w, h, col):
        """graph-memory pool gauge: filled slots up to the cap M"""
        self.rbox(x, y, w, h, fc="white", ec=INK2, lw=0.55, r=0.012, z=6)
        fills = [0.80, 0.55, 0.35, 0.70]
        sh = (h - 0.03) / 5
        for i, a in enumerate(fills):
            self.ax.add_patch(Rectangle((x + 0.02, y + 0.015 + i * sh + 0.004), w - 0.04, sh - 0.008, fc=mix(col, a), ec="none", zorder=6.1))
        self.line([x - 0.02, x + w + 0.02], [y + h - 0.012, y + h - 0.012], col=col, lw=0.8, z=6.3)

    def ico_eager(self, cx, cy, r=0.075):
        self.ax.add_patch(Circle((cx, cy), r, fc="white", ec=INK, lw=0.7, zorder=6))
        self.text(cx, cy - 0.002, r"$\mathrm{E}$", fs=FS_S)

    def ico_hist(self, x, y, w, h, hi=0, col=OFF):
        vals = [1.0, 0.78, 0.56, 0.40, 0.27, 0.17]
        bw = w / len(vals)
        for i, v in enumerate(vals):
            c = col if i < hi else "#a9b2ba"
            self.ax.add_patch(Rectangle((x + i * bw + 0.006, y), bw - 0.012, v * h, fc=c, ec="none", zorder=6))
        self.line([x - 0.01, x + w + 0.01], [y, y], col=INK2, lw=0.55, z=6.1)
        if hi:
            bx = x + hi * bw
            self.line([bx, bx], [y, y + h], col=INK, lw=0.6, z=6.2, ls=(0, (1.6, 1.0)))

    def ico_disk(self, cx, cy, w=0.16, h=0.15, col=OFF):
        e = 0.05
        y0 = cy - h / 2
        self.ax.add_patch(Ellipse((cx, y0), w, e, fc=mix(col, 0.55), ec=col, lw=0.6, zorder=6))
        self.ax.add_patch(Rectangle((cx - w / 2, y0), w, h - 0.0, fc=mix(col, 0.55), ec="none", zorder=6.05))
        self.line([cx - w / 2, cx - w / 2], [y0, y0 + h], col=col, lw=0.6, z=6.1)
        self.line([cx + w / 2, cx + w / 2], [y0, y0 + h], col=col, lw=0.6, z=6.1)
        for k in (1, 2):
            self.ax.add_patch(Arc((cx, y0 + k * h / 3), w, e, theta1=180, theta2=360, ec=col, lw=0.45, zorder=6.12))
        self.ax.add_patch(Ellipse((cx, y0 + h), w, e, fc=mix(col, 0.25), ec=col, lw=0.6, zorder=6.2))

    # ---------------------------------------------------------------- check + save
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
                print(f"[{name}] OVERFLOW {t.get_text()!r}: x {a:.3f}-{c:.3f} y {b:.3f}-{d:.3f} | box x {x0:.3f}-{x1:.3f} y {y0:.3f}-{y1:.3f}")
        sizes = [t.get_fontsize() for t in self.ax.texts]
        print(f"[{name}] checked {len(self.checks)} texts, overflows: {bad}, min font {min(sizes):.2f} pt")
        return bad

    def save(self, out: Path, name: str):
        out.mkdir(parents=True, exist_ok=True)
        md = {"CreationDate": None, "Creator": None, "Producer": None}
        self.fig.savefig(out / f"{name}.pdf", format="pdf", metadata=md, facecolor="white")
        self.fig.savefig(out / f"{name}.png", format="png", dpi=300, facecolor="white", metadata={"Software": None})


# ==================================================================== shared rows
STREAM = [(512, 1, False), (768, 4, True), (512, 2, False), (768, 1, False), (512, 4, True), (256, 2, False)]


def lab(hh, b, cfg):
    return f"${hh}^2\\!\\times\\!{b}$" + (" CFG" if cfg else "")


def stream_row(cv, ytop, ybot):
    """heading line + request cards (side ~ resolution, depth = batch B, dashed frame = CFG) with labels; returns bottom y"""
    ty = ytop - 0.075
    cv.text(0.03, ty, "Request stream", ha="left", fs=FS_H, weight="bold", box=(0, ty - 0.08, 1.0, ty + 0.08))
    cv.text(0.98, ty, r"shape $s=(H,W,B,\gamma)$", ha="left", fs=FS, box=(0.9, ty - 0.08, 2.15, ty + 0.08))
    cv.arrow((2.62, ty), (3.46, ty), lw=0.6, ms=5)
    cv.text(2.58, ty - 0.004, "arrival", ha="right", fs=FS_S, style="italic", box=(2.1, ty - 0.08, 2.6, ty + 0.08))
    side = {256: 0.095, 512: 0.120, 768: 0.160}
    lab_y = ybot + 0.045
    base = lab_y + 0.075
    slot = 0.555
    for i, (hh, b, cfg) in enumerate(STREAM):
        sx = 0.06 + i * slot
        s = side[hh]
        depth = (b - 1) * 0.022
        cx = sx + slot / 2 - 0.04
        cv.req_stack(cx - (s + depth) / 2, base, s, b, cfg)
        cv.text(cx, lab_y, lab(hh, b, cfg), fs=FS_S, box=(sx - 0.03, ybot - 0.02, sx + slot - 0.02, lab_y + 0.065))
    cv.text(3.43, base + 0.06, r"$\cdots$", fs=FS)


STREAM_C = [(512, 1, False), (768, 4, True), (512, 2, False), (256, 2, False), (512, 4, True)]


def stream_row_compact(cv, y0, y1):
    """v9b (2026-12-08, height budget): heading block on the left, request cards on a timeline arrow (arrival order), labels below"""
    h = y1 - y0
    cv.text(0.03, y0 + h * 0.70, "Request\nstream", ha="left", fs=FS_H, weight="bold", linespacing=1.0,
            box=(0, y0 + h * 0.40, 0.70, y1))
    cv.text(0.03, y0 + h * 0.20, r"$s=(H,W,B,\gamma)$", ha="left", fs=FS_S, box=(0, y0, 0.80, y0 + h * 0.40))
    side = {256: 0.085, 512: 0.105, 768: 0.135}
    lab_y = y0 + 0.045
    base = lab_y + 0.068
    x_start, slot = 0.80, 0.50
    ty = base + 0.06
    cv.arrow((x_start - 0.02, ty), (3.47, ty), col="#9aa5ae", lw=0.6, ms=5, z=2.5)
    cv.text(3.47, ty + 0.075, "arrival", ha="right", fs=FS_S, style="italic", color=INK2, box=(3.0, ty + 0.02, 3.5, y1))
    for i, (hh, b, cfg) in enumerate(STREAM_C):
        sx = x_start + i * slot
        s = side[hh]
        depth = (b - 1) * 0.019
        cx = sx + slot / 2 - 0.03
        cv.req_stack(cx - (s + depth) / 2, base, s, b, cfg)
        cv.text(cx, lab_y, lab(hh, b, cfg), fs=FS_S, box=(sx - 0.035, y0 - 0.01, sx + slot - 0.015, lab_y + 0.06))
    cv.text(3.33, base + 0.025, r"$\cdots$", fs=FS)


def cost_row(cv, y0, y1, x0=0.03, x1=3.47):
    """per-shape cost model: slate title block + four quantity chips"""
    h = y1 - y0
    cv.ax.add_patch(FancyBboxPatch((x0 + SHADOW[0], y0 + SHADOW[1]), x1 - x0, h, boxstyle="round,pad=0,rounding_size=0.05",
                                   fc="#000000", ec="none", alpha=0.13, zorder=0.5))
    p = cv.rbox(x0, y0, x1 - x0, h, fc=mix(SLATE, 0.08), ec=SLATE, lw=0.8, r=0.05, z=1)
    bw = 0.80
    band = Rectangle((x0, y0), bw, h, fc=SLATE, ec="none", zorder=1.2)
    cv.ax.add_patch(band)
    band.set_clip_path(p)
    cv.text(x0 + bw / 2, y0 + h * 0.66, "Per-shape\ncost model", fs=FS_H, weight="bold", color="white", linespacing=1.0,
            box=(x0, y0, x0 + bw, y1))
    cv.text(x0 + bw / 2, y0 + h * 0.20, r"$m\in\{\mathrm{E,G,C,CG}\}$", fs=FS_S, color="white", box=(x0, y0, x0 + bw, y1))
    chips = [(r"$c_m(s,\tau)$", "one-time cost"), (r"$\ell_m(s)$", "latency"), (r"$\mu_m(s)$", "graph memory"),
             (r"$n^{*}\!=c/\Delta$", "break-even")]
    cx0, gap = x0 + bw + 0.06, 0.045
    cw = (x1 - 0.06 - cx0 - gap * (len(chips) - 1)) / len(chips)
    for i, (sym, name) in enumerate(chips):
        xx = cx0 + i * (cw + gap)
        cy0, ch = y0 + 0.045, h - 0.09
        cv.rbox(xx, cy0, cw, ch, fc="white", ec=mix(SLATE, 0.55), lw=0.5, r=0.03, z=2, shadow=True)
        cv.text(xx + cw / 2, cy0 + ch * 0.66, sym, fs=FS_H + 0.4, box=(xx, cy0, xx + cw, cy0 + ch))
        cv.text(xx + cw / 2, cy0 + ch * 0.26, name, fs=FS_S, color=INK2, box=(xx, cy0, xx + cw, cy0 + ch))


def serve_row(cv, y0, y1, xs0, xs1, xt0, xt1):
    """serving process (GPU) -> total service time T (stopwatch)"""
    h = y1 - y0
    cv.rbox(xs0, y0, xs1 - xs0, h, fc=SLATE, ec=SLATE, lw=0.8, r=0.05, z=2, shadow=True)
    cv.gpu(xs0 + 0.17, (y0 + y1) / 2, s=0.13, col=SLATE, ec="white")
    cv.text(xs0 + 0.32, (y0 + y1) / 2, "Serving process", ha="left", fs=FS_H, weight="bold", color="white", box=(xs0, y0, xs1, y1))
    cv.rbox(xt0, y0, xt1 - xt0, h, fc="white", ec=SLATE, lw=0.8, r=0.05, z=2, shadow=True)
    cv.stopwatch(xt0 + 0.14, (y0 + y1) / 2 - 0.012, r=0.068)
    tx = xt0 + 0.27
    cv.text(tx, y0 + h * 0.68, r"Total service time $T$", ha="left", fs=FS, weight="bold", box=(xt0, y0, xt1, y1))
    cv.text(tx, y0 + h * 0.28, "incl. all per-process one-time costs", ha="left", fs=FS_S, color=INK2, box=(xt0, y0, xt1 - 0.03, y1))
    cv.arrow((xs1 + 0.005, (y0 + y1) / 2), (xt0 - 0.008, (y0 + y1) / 2), col=SLATE, lw=0.9, ms=6.5)


# ==================================================================== main layout: two side-by-side route columns
def step(cv, x, y, w, h, col, icon, l1, l2):
    cv.rbox(x, y, w, h, fc="white", ec=mix(col, 0.55), lw=0.5, r=0.03, z=2, shadow=True)
    icon(x + 0.04, y, 0.24, h)
    tx = x + 0.32
    cv.text(tx, y + h * 0.71, l1, ha="left", fs=FS, weight="bold", box=(x + 0.28, y, x + w - 0.02, y + h))
    cv.text(tx, y + h * 0.305, l2, ha="left", fs=FS_S, color=INK2, box=(x + 0.28, y, x + w - 0.02, y + h))


def main(out):
    cv = Canvas(W, H)
    s_bot = 1.715
    stream_row_compact(cv, s_bot, H - 0.01)
    c0, c1 = 1.345, 1.655
    cost_row(cv, c0, c1)
    cv.arrow((W / 2, s_bot - 0.005), (W / 2, c1 + 0.01), lw=0.8)
    r0, r1 = 0.33, 1.285
    pw, gap = 1.685, 0.07
    xo, xf = 0.03, 0.03 + pw + gap
    th = 0.15
    cv.panel(xo, r0, pw, r1 - r0, ON, "Online bucket cache (Ours)", th=th)
    cv.panel(xf, r0, pw, r1 - r0, OFF, "Offline ahead-of-time build", th=th)
    pad, sg = 0.035, 0.045
    sh = (r1 - r0 - th - 2 * pad - 2 * sg) / 3
    top = r1 - th - pad
    ys = [top - sh, top - 2 * sh - sg, top - 3 * sh - 2 * sg]
    sw = pw - 0.10

    def I_be(x, y, w, h):
        cv.ico_breakeven(x + 0.025, y + 0.045, w - 0.06, h - 0.09, ON)

    def I_pool(x, y, w, h):
        cv.ico_pool(x + 0.05, y + 0.035, w - 0.10, h - 0.07, ON)

    def I_eager(x, y, w, h):
        cv.ico_eager(x + w / 2 - 0.01, y + h / 2, r=0.072)

    def I_prior(x, y, w, h):
        cv.ico_hist(x + 0.01, y + 0.045, w - 0.03, h - 0.09, hi=0)

    def I_sel(x, y, w, h):
        cv.ico_hist(x + 0.01, y + 0.045, w - 0.03, h - 0.09, hi=3)

    def I_disk(x, y, w, h):
        cv.ico_disk(x + w / 2 - 0.01, y + h / 2 - 0.005, w=0.17, h=0.11)

    on_steps = [(I_be, "Admission", "ski rental / prior reuse"),
                (I_pool, r"Graph pool $\leq M$", "cost-aware eviction"),
                (I_eager, r"Rare shapes $\rightarrow$ eager", "below break-even or over $M$")]
    off_steps = [(I_prior, "Prior workload", r"expected counts $\hat{n}_s$"),
                 (I_sel, r"Select bounded set $\mathcal{K}$", "net saving, build budget"),
                 (I_disk, "AOT packages on disk", "built once, loaded per process")]
    for (xp, col, steps) in ((xo, ON, on_steps), (xf, OFF, off_steps)):
        for k, (ic, l1, l2) in enumerate(steps):
            step(cv, xp + 0.05, ys[k], sw, sh, col, ic, l1, l2)
            if k:
                cv.arrow((xp + 0.05 + 0.15, ys[k - 1] - 0.004), (xp + 0.05 + 0.15, ys[k] + sh + 0.006), col=col, lw=0.8, ms=5)
    # cost model drives both routes
    for xp, col in ((xo, ON), (xf, OFF)):
        cx = xp + pw / 2
        cv.arrow((cx, c0 - 0.005), (cx, r1 + 0.008), col=col, lw=0.9)
    # both routes feed the serving process
    b0, b1 = 0.02, 0.26
    xs0, xs1, xt0, xt1 = 0.03, 1.47, 1.60, 3.47
    yb = (r0 + b1) / 2 - 0.005
    xon, xoff_in, xoff_out = xo + pw / 2, 1.28, xf + 0.30
    cv.arrow((xon, r0 - 0.004), (xon, b1 + 0.008), col=ON, lw=0.9)
    cv.line([xoff_out, xoff_out], [r0 - 0.004, yb], col=OFF, lw=0.9)
    cv.line([xoff_out, xoff_in], [yb, yb], col=OFF, lw=0.9)
    cv.arrow((xoff_in, yb + 0.004), (xoff_in, b1 + 0.008), col=OFF, lw=0.9)
    serve_row(cv, b0, b1, xs0, xs1, xt0, xt1)
    bad = cv.verify("main")
    cv.save(out, "fig_framework_col")
    return bad


# ==================================================================== alternative: stacked horizontal lanes, icon cards
def card(cv, x, y, w, h, col, icon, lines):
    cv.rbox(x, y, w, h, fc="white", ec=mix(col, 0.55), lw=0.5, r=0.03, z=2, shadow=True)
    icon(x + w / 2, y + h - 0.105)
    cv.text(x + w / 2, y + 0.075, lines, fs=FS_S, linespacing=1.05, box=(x + 0.01, y, x + w - 0.01, y + h - 0.20))


def alt(out):
    """alternative: two stacked horizontal lanes with icon cards; left bus = cost model -> lanes, right bus = lanes -> serving"""
    cv = Canvas(W, H)
    s_bot = 2.005
    stream_row(cv, H, s_bot)
    c0, c1 = 1.525, 1.915
    cost_row(cv, c0, c1)
    cv.arrow((W / 2, s_bot - 0.012), (W / 2, c1 + 0.01), lw=0.8)
    lx, lw_ = 0.13, 3.18
    th, gap = 0.15, 0.055
    b0, b1 = 0.03, 0.30
    top_l, bot_l = c0 - 0.07, b1 + 0.075
    lh = (top_l - bot_l - gap) / 2
    up, lo = top_l - lh, bot_l
    cv.panel(lx, up, lw_, lh, ON, "Online shape-aware cache", th=th, sub="decided while serving")
    cv.panel(lx, lo, lw_, lh, OFF, "Offline ahead-of-time build", th=th, sub="built before serving")
    agap = 0.10
    cw = (lw_ - 0.10 - 2 * agap) / 3
    ch = lh - th - 0.056
    xs = [lx + 0.05 + k * (cw + agap) for k in range(3)]

    def row(y, col, items):
        for k, (ic, txt) in enumerate(items):
            x = xs[k]
            cv.rbox(x, y, cw, ch, fc="white", ec=mix(col, 0.55), lw=0.5, r=0.03, z=2, shadow=True)
            ic(x + 0.03, y, 0.22, ch)
            cv.text(x + 0.28, y + ch / 2, txt, ha="left", fs=FS_S, linespacing=1.05, box=(x + 0.26, y, x + cw - 0.006, y + ch))
            if k:
                cv.arrow((xs[k - 1] + cw + 0.008, y + ch / 2), (x - 0.010, y + ch / 2), col=col, lw=0.8, ms=5)

    yU, yL = up + 0.028, lo + 0.028
    row(yU, ON, [(lambda x, y, w, h: cv.ico_breakeven(x + 0.01, y + 0.07, w - 0.04, h - 0.14, ON), "$\\bf{Admission}$\nski rental /\nprior reuse"),
                 (lambda x, y, w, h: cv.ico_pool(x + 0.04, y + 0.05, w - 0.08, h - 0.10, ON), "$\\bf{Graph\\ pool}$ $\\leq\\!M$\ncost-aware\neviction"),
                 (lambda x, y, w, h: cv.ico_eager(x + w / 2 - 0.01, y + h / 2, r=0.072), "$\\bf{Rare\\ shapes}$\n$\\rightarrow$ eager")])
    row(yL, OFF, [(lambda x, y, w, h: cv.ico_hist(x, y + 0.07, w - 0.02, h - 0.14, hi=0), "$\\bf{Prior\\ workload}$\nexpected\ncounts $\\hat{n}_s$"),
                  (lambda x, y, w, h: cv.ico_hist(x, y + 0.07, w - 0.02, h - 0.14, hi=3), "$\\bf{Bounded\\ set}$ $\\mathcal{K}$\nnet saving,\nbuild budget"),
                  (lambda x, y, w, h: cv.ico_disk(x + w / 2 - 0.01, y + h / 2, w=0.17, h=0.12), "$\\bf{AOT\\ packages}$\non disk")])
    # left bus: cost model -> both lanes
    bx = 0.07
    cv.line([bx, bx], [c0 + 0.0, lo + lh * 0.45], col=SLATE, lw=0.9)
    cv.arrow((bx, up + lh * 0.45), (lx - 0.008, up + lh * 0.45), col=ON, lw=0.9)
    cv.arrow((bx, lo + lh * 0.45), (lx - 0.008, lo + lh * 0.45), col=OFF, lw=0.9)
    # right bus: both lanes -> serving process (bottom right)
    rx = lx + lw_ + 0.085
    yu, yl = up + lh * 0.45, lo + lh * 0.45
    cv.line([lx + lw_ + 0.004, rx], [yu, yu], col=ON, lw=0.9)
    cv.line([lx + lw_ + 0.004, rx], [yl, yl], col=OFF, lw=0.9)
    cv.line([rx, rx], [yu, yl], col=SLATE, lw=0.9)
    cv.arrow((rx, yl), (rx, b1 + 0.008), col=SLATE, lw=0.9)
    xs0, xs1 = 2.30, 3.47
    cv.rbox(xs0, b0, xs1 - xs0, b1 - b0, fc=SLATE, ec=SLATE, lw=0.8, r=0.05, z=2, shadow=True)
    cv.gpu(xs0 + 0.16, (b0 + b1) / 2, s=0.12, col=SLATE, ec="white")
    cv.text(xs0 + 0.30, (b0 + b1) / 2, "Serving process", ha="left", fs=FS, weight="bold", color="white", box=(xs0, b0, xs1, b1))
    xt0, xt1 = 0.03, 2.17
    cv.rbox(xt0, b0, xt1 - xt0, b1 - b0, fc="white", ec=SLATE, lw=0.8, r=0.05, z=2, shadow=True)
    cv.stopwatch(xt0 + 0.14, (b0 + b1) / 2 - 0.012, r=0.066)
    cv.text(xt0 + 0.27, b0 + (b1 - b0) * 0.68, r"Total service time $T$", ha="left", fs=FS, weight="bold", box=(xt0, b0, xt1, b1))
    cv.text(xt0 + 0.27, b0 + (b1 - b0) * 0.28, "incl. all per-process one-time costs", ha="left", fs=FS_S, color=INK2, box=(xt0, b0, xt1, b1))
    cv.arrow((xs0 - 0.005, (b0 + b1) / 2), (xt1 + 0.008, (b0 + b1) / 2), col=SLATE, lw=0.9, ms=6.5)
    bad = cv.verify("alt")
    cv.save(out, "fig_framework_col_alt")
    return bad


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else sv.FIG_DIR
    main(out)
    # alt(out)  # v9b: the alternative layout was not adapted to the compact height and is not used in the paper
