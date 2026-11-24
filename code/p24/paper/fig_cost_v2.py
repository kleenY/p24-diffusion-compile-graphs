"""Fig.2 two-panel version (T08, 2026-11-20).  New file; fig_cost.py and fig2a_r.pdf are left unchanged.

  (a) identical content to fig_cost.fig2a (r_points() from fig_cost.py), drawn on the left axis of a 2-panel single-column figure.
  (b) one-time cost of the first C1+G1 request, stacked by component (first-call time of text encoder / UNet / VAE compilation, plus
      'other' = first_req_s - sum of the three, i.e. graph capture, residual first-call work and first inference), for the three
      Table-I shapes (512^2 B1, 768^2 B1, 512^2 B4+CFG) and two cold levels (empty cache, warm disk cache).
      Source: results/S2/cost_table/merged/cost_table.csv, arm C1+G1 (same file/values as Tab. I).  Block A (cost_v2) is NOT mixed in:
      its in-process cells do not cover 512^2 B4+CFG and its cold cells would differ from Tab. I; block A enters the text only.

    python -m p24.paper.fig_cost_v2 [--out paper/paper/figs/fig2_r_cost_v2.pdf]
CPU only; deterministic PDF.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

from p24.paper import style as st
from p24.paper.fig_cost import ARMS, CT, _read, r_points, check_against_hs2

SHAPES = [("512", "512", "1", "0", "512$^2$ B1"), ("768", "768", "1", "0", "768$^2$ B1"), ("512", "512", "4", "1", "512$^2$ B4+CFG")]
TIERS = [("cold_empty", "empty"), ("cold_diskcache", "disk")]
COMPS = [("fc_te_s", "text enc. compile", st.SERIES[2]), ("fc_unet_s", "UNet compile", st.SERIES[3]),
         ("fc_vae_s", "VAE compile", st.SERIES[6])]
OTHER_COL = st.MUTED
FIG_SIZE = (st.COL_W, 1.9)


def stack_points(root: Path = st.ROOT) -> List[Dict]:
    ct = {(r["arm"], r["H"], r["W"], r["B"], r["cfg"]): r for r in _read(root, CT)}
    out = []
    for h, w, b, c, lab in SHAPES:
        r = ct[("C1+G1", h, w, b, c)]
        for tier, tl in TIERS:
            first = float(r[f"first_req_s__{tier}"])
            parts = [float(r[f"{k}__{tier}"]) for k, *_ in COMPS]
            out.append(dict(shape=lab, tier=tl, first=first, parts=parts, other=first - sum(parts), n=int(float(r[f"n__{tier}"]))))
    return out


def fig2_two_panel(out: Path, root: Path = st.ROOT) -> Dict:
    plt = st.mpl()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=FIG_SIZE, facecolor="white", gridspec_kw={"width_ratios": [1.0, 0.95]})
    # ---- (a): same as fig_cost.fig2a
    st.style_ax(ax)
    pts = r_points(root)
    for arm, label, col, mk in ARMS:
        p = [d for d in pts if d["arm"] == arm]
        x = [d["e0_ms"] for d in p]
        y = [100 * d["r"] for d in p]
        err = [[100 * (d["r"] - d["r_lo"]) for d in p], [100 * (d["r_hi"] - d["r"]) for d in p]]
        ax.errorbar(x, y, yerr=err, fmt=mk, color=col, ms=2.4, mew=0, elinewidth=0.6, capsize=0, label=label, zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("E0 steady latency (ms, log)", color=st.INK2, labelpad=1)
    ax.set_ylabel("Steady speed-up r (%)", color=st.INK2, labelpad=1)
    ax.set_ylim(0, 36)
    ax.minorticks_off()
    ax.set_xticks([50, 100, 200, 500, 1000])
    ax.set_xticklabels(["50", "100", "200", "500", "1000"])
    ax.legend(loc="upper right", frameon=False, handletextpad=0.1, borderaxespad=0.1, fontsize=5.4, labelspacing=0.2)
    ax.set_title("(a)", loc="left", fontsize=7, pad=1.5)
    # ---- (b): stacked one-time cost
    st.style_ax(bx)
    bx.grid(False, axis="x")
    sp = stack_points(root)
    xs, xt, xl = [], [], []
    for i, d in enumerate(sp):
        x = (i // 2) * 2.9 + (i % 2) * 1.12
        xs.append(x)
        bot = 0.0
        for j, (_, _, col) in enumerate(COMPS):
            bx.bar(x, d["parts"][j], 0.9, bottom=bot, color=col, linewidth=0, zorder=3)
            bot += d["parts"][j]
        bx.bar(x, d["other"], 0.9, bottom=bot, color=OTHER_COL, linewidth=0, zorder=3)
        bx.text(x, d["first"] + 0.8, f"{d['first']:.0f}", ha="center", va="bottom", fontsize=5.2, color=st.INK2)
        xt.append(x)
        xl.append(d["tier"])
    bx.set_xticks(xt)
    bx.set_xticklabels(xl, fontsize=4.8)
    for k, (*_, lab) in enumerate(SHAPES):
        bx.text(k * 2.9 + 0.56, -0.14, lab, transform=bx.get_xaxis_transform(), ha="center", va="top", fontsize=5.0, color=st.INK2)
    bx.set_ylabel("First C1+G1 request (s)", color=st.INK2, labelpad=1)
    bx.set_ylim(0, 66)
    bx.set_xlim(-0.7, 2 * 2.9 + 1.9)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in COMPS] + [plt.Rectangle((0, 0), 1, 1, color=OTHER_COL)]
    bx.legend(handles, [l for _, l, _ in COMPS] + ["other (capture etc.)"], loc="upper right", frameon=False, ncol=2, fontsize=4.9,
              handletextpad=0.3, borderaxespad=0.1, columnspacing=0.6, labelspacing=0.2, handlelength=0.9)
    bx.set_title("(b)", loc="left", fontsize=7, pad=1.5)
    fig.subplots_adjust(left=0.085, right=0.995, bottom=0.25, top=0.92, wspace=0.28)
    st.save_pdf(fig, out)
    plt.close(fig)
    res = dict(check_against_hs2(root))
    res["stack"] = [(d["shape"].replace("\n", " "), d["tier"], round(d["first"], 2), [round(p, 2) for p in d["parts"]], round(d["other"], 2), d["n"]) for d in sp]
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(st.FIG_DIR / "fig2_r_cost_v2.pdf"))
    a = ap.parse_args(argv)
    res = fig2_two_panel(Path(a.out))
    print(f"wrote {a.out}")
    for k, v in res.items():
        print(k, v)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
