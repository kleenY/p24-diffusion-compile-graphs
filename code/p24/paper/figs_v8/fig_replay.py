"""Fig. (v8) real replay traces: cumulative service time relative to Eager vs request index.  CPU only, read-only on results.

    python -B code/p24/paper/figs_v8/fig_replay.py        -> paper/latex/figs_v8/fig_replay.{pdf,png}, replay_summary.csv

Processes (exactly those of the verdict files; 3 processes per arm, p0-p2):
  (a) empty caches, N=1000, stream W2 seed 135   (results/S4X/x8/verdict/h12_verdict.json):  B0, B1, Ours  from x8/real/raw
  (b) warm disk cache, N=10^4, stream W2 seed 133 (results/S4X/x9/verdict/h123_verdict.json): B0 and B1-AOT from x9/real/raw,
      B1 and Ours from x5/real/raw (the verdict's B1_X5 / Ours_X5).  The x9 bridge processes (p3) are not plotted.
Cumulative service time after request i = t_end_s[i] - t_start_s[0]; its last value is the meta 'service_s' that the verdicts use
(sum of dur_ms is 0.1-0.15 % smaller: it omits the small loop gaps between requests).
Curve = mean over processes of cum_arm,p(i) - mean_p cum_Eager,p(i); band = min/max over processes of cum_arm,p(i) - mean_p cum_Eager,p(i).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import style_v8 as sv

ROOT, FIG = sv.ROOT, sv.FIG_DIR
RAW = {k: ROOT / f"results/S4X/{k}/real/raw" for k in ("x5", "x8", "x9")}
VER = {k: ROOT / f"results/S4X/{k}/verdict" for k in ("x5", "x8", "x9")}

# panel -> list of (display name, colour key, directory key, file prefix, stream)
PANELS = {
    "a": dict(title="Empty caches, $N=10^3$", n=1000, stream="W2_N1000_seed135_B", arms=[
        ("Eager", "x8", "B0"), ("Compile-on-first-use", "x8", "B1"), ("Ours", "x8", "Ours")]),
    "b": dict(title="Warm disk cache, $N=10^4$", n=10000, stream="W2_N10000_seed133_B", arms=[
        ("Eager", "x9", "B0"), ("Compile-on-first-use", "x5", "B1"), ("Ours", "x5", "Ours"), ("AOT-all", "x9", "B1-AOT")]),
}
BRIDGE = [("Compile-on-first-use (bridge)", "x9", "B1", 3), ("Ours (bridge)", "x9", "Ours", 3)]
PROCS = (0, 1, 2)


# Compact input (this repository): results/S5/paper_v8/replay_cumulative.csv holds, for every plotted process, the cumulative
# service time c_i = t_end_s[i] - t_start_s[0] (exact float64 repr) taken from the raw per-request CSV of the experiment, and
# replay_service_s.csv the 'service_s' of the process meta file.  extract_replay_cumulative.py builds both from the raw
# directories (results/S4X/{x5,x8,x9}/real/raw), which are not part of the repository (36 MB).
CUM_CSV = ROOT / "results/S5/paper_v8/replay_cumulative.csv"
SVC_CSV = ROOT / "results/S5/paper_v8/replay_service_s.csv"
_CACHE = {}


def _table():
    if not _CACHE:
        series = {}
        for r in csv.DictReader(open(CUM_CSV, newline="")):
            series.setdefault((r["source"], r["policy"], r["stream"], int(r["process"])), []).append((int(r["idx"]), float(r["cum_s"])))
        svc = {(r["source"], r["policy"], r["stream"], int(r["process"])): float(r["service_s"]) for r in csv.DictReader(open(SVC_CSV, newline=""))}
        for k, v in series.items():
            v.sort()
            assert [i for i, _ in v] == list(range(len(v))), k
            _CACHE[k] = (np.array([c for _, c in v]), svc[k])
    return _CACHE


def cum(d, pol, stream, p):
    c, service_s = _table()[(d, pol, stream, p)]
    assert abs(c[-1] - service_s) < 1e-6, (d, pol, stream, p, c[-1], service_s)        # same total as the verdicts
    return c


def load(pn, name, d, pol, stream, procs=PROCS):
    return np.array([cum(d, pol, stream, p) for p in procs])


def crossings(diff):
    """1-based request counts at which the mean curve changes sign (first value after the change)."""
    s = np.sign(diff)
    s[s == 0] = 1
    return np.where(s[1:] * s[:-1] < 0)[0] + 2


def verdict_ratios():
    """ratios the verdict files report (all processes): {(panel, arm): ratio}"""
    v8 = json.loads((VER["x8"] / "h12_verdict.json").read_text())["verdict_all_processes"]
    v9 = json.loads((VER["x9"] / "h123_verdict.json").read_text())
    va, vb = v9["verdict_all_processes"], v9["verdict_excluding_flagged"]["bridge"]["substituted_version"]
    return {("a", "Ours"): v8["H1"]["ratio_Ours_over_B0"], ("a", "Compile-on-first-use"): v8["H2"]["ratio_B1_over_B0"],
            ("b", "Compile-on-first-use"): va["H1"]["ratio_B1X5_over_B0"], ("b", "Ours"): va["H2"]["ratio_OursX5_over_B0"],
            ("b", "AOT-all"): va["H3"]["ratio_AOT_over_B0"],
            ("b", "Compile-on-first-use (bridge)"): vb["H1_bridge"]["ratio_B1bridge_over_B0"],
            ("b", "Ours (bridge)"): vb["H2_bridge"]["ratio_OursBridge_over_B0"]}


def main():
    vr = verdict_ratios()
    data, summary = {}, []
    for pn, P in PANELS.items():
        cums = {name: load(pn, name, d, pol, P["stream"]) for name, d, pol in P["arms"]}
        e_mean = cums["Eager"].mean(0)
        e_T = e_mean[-1]
        out = {}
        for name, d, pol in P["arms"]:
            c = cums[name]
            diff = c.mean(0) - e_mean
            lo, hi = (c - e_mean).min(0), (c - e_mean).max(0)
            cr = crossings(diff) if name != "Eager" else np.array([], int)
            down = [i for i in cr if diff[i - 1] < 0]                 # crossings from above to below zero
            # break-even = last downward crossing after which the mean curve stays below Eager; only meaningful if the arm was
            # clearly behind Eager before (max excursion >= 1 s); otherwise (Ours, empty caches: +0.14 s at most) it is a tie
            persistent = int(down[-1]) if (down and diff[-1] < 0 and diff.max() >= 1.0) else ""
            out[name] = dict(diff=diff, lo=lo, hi=hi, cross=cr, persistent=persistent)
            summary.append(dict(arm=name, panel=f"({pn}) {'empty' if pn == 'a' else 'warm disk'} N={P['n']}", source=f"{d}/{pol}",
                                n_processes=c.shape[0], mean_total_s=round(float(c[:, -1].mean()), 3),
                                min_total_s=round(float(c[:, -1].min()), 3), max_total_s=round(float(c[:, -1].max()), 3),
                                ratio_to_eager=round(float(c[:, -1].mean() / e_T), 4),
                                final_minus_eager_s=round(float(diff[-1]), 3),
                                max_above_eager_s=round(float(diff.max()), 3), max_above_at_request=int(diff.argmax() + 1),
                                first_crossing_request=int(cr[0]) if len(cr) else "",
                                persistent_breakeven_request=persistent, n_sign_changes=len(cr),
                                verdict_ratio=vr.get((pn, name), ""), ))
        data[pn] = out
        if pn == "b":                                                   # bridge processes: listed in the csv only
            for name, d, pol, p in BRIDGE:
                c = load(pn, name, d, pol, P["stream"], procs=(p,))
                diff = c.mean(0) - e_mean
                summary.append(dict(arm=name, panel="(b) warm disk N=10000", source=f"{d}/{pol}_p{p}", n_processes=1,
                                    mean_total_s=round(float(c[0, -1]), 3), min_total_s=round(float(c[0, -1]), 3),
                                    max_total_s=round(float(c[0, -1]), 3), ratio_to_eager=round(float(c[0, -1] / e_T), 4),
                                    final_minus_eager_s=round(float(diff[-1]), 3), max_above_eager_s=round(float(diff.max()), 3),
                                    max_above_at_request=int(diff.argmax() + 1), first_crossing_request="",
                                    persistent_breakeven_request="", n_sign_changes="", verdict_ratio=vr.get((pn, name), "")))

    for r in summary:
        r["ratio_minus_verdict"] = "" if r["verdict_ratio"] == "" else round(r["ratio_to_eager"] - r["verdict_ratio"], 4)
        if r["verdict_ratio"] != "":
            r["verdict_ratio"] = round(r["verdict_ratio"], 4)
            if abs(r["ratio_minus_verdict"]) > 5e-4:
                print("MISMATCH vs verdict:", r["panel"], r["arm"], r["ratio_to_eager"], r["verdict_ratio"])
    FIG.mkdir(parents=True, exist_ok=True)
    with open(FIG / "replay_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    plt = sv.mpl(7.5)
    fig = plt.figure(figsize=(sv.COL_W, 2.62))
    gs = fig.add_gridspec(2, 1, left=0.155, right=0.962, top=0.855, bottom=0.115, hspace=0.72)
    axes = {"a": fig.add_subplot(gs[0]), "b": fig.add_subplot(gs[1])}
    labels = {"a": "(a)", "b": "(b)"}
    handles = {}
    for pn, ax in axes.items():
        P = PANELS[pn]
        sv.style_ax(ax)
        x = np.arange(1, P["n"] + 1)
        ax.axhline(0, color=sv.METHOD_COLOR["Eager"], lw=0.6, zorder=4)
        for name, d, pol in P["arms"]:
            if name == "Eager":
                continue
            col = sv.METHOD_COLOR[name]
            o = data[pn][name]
            ax.fill_between(x, o["lo"], o["hi"], color=col, alpha=0.22, lw=0, zorder=1)
            h, = ax.plot(x, o["diff"], color=col, lw=1.0, zorder=3, label=name)
            handles[name] = h
            if o["persistent"] != "":
                k = o["persistent"]
                ax.plot([k], [0], marker="o", ms=3.4, mfc="white", mec=col, mew=0.9, zorder=5, clip_on=False)
        ax.set_xlim(0, P["n"])
        ax.set_xlabel("Request index", labelpad=1.5)
        sv.panel_label(ax, labels[pn], x=0.0, y=1.02)
        ax.text(0.075, 1.02, P["title"], transform=ax.transAxes, fontsize=7.5, va="bottom", ha="left")
        ax.tick_params(pad=1.5)
    axes["a"].set_yticks([0, 250, 500, 750]); axes["a"].set_ylim(-25, 800)
    axes["b"].set_yticks([-300, -200, -100, 0, 100]); axes["b"].set_ylim(-345, 140)
    axes["a"].set_xticks([0, 200, 400, 600, 800, 1000])
    axes["b"].set_xticks([0, 2000, 4000, 6000, 8000, 10000])
    # panel-specific annotations
    a, b = axes["a"], axes["b"]
    oa = data["a"]["Ours"]
    a.annotate(f"Ours: {oa['diff'][-1]:+.1f} s at $N$ = 10$^3$\n(overlaps the Eager line)".replace("-", "\u2212"), xy=(1000, 0), xytext=(990, 330),
               ha="right", va="center", fontsize=6.5, color=sv.METHOD_COLOR["Ours"],
               arrowprops=dict(arrowstyle="-", lw=0.5, color=sv.METHOD_COLOR["Ours"], shrinkA=0, shrinkB=2))
    # break-even labels in (b)
    for name, dy in (("Compile-on-first-use", -62), ("Ours", -62), ("AOT-all", -62)):
        k = data["b"][name]["persistent"]
        if k != "":
            col = sv.METHOD_COLOR[name]
            b.annotate(f"{k}", xy=(k, 0), xytext=(k, dy), ha="center", va="top", fontsize=6.3, color=col,
                       arrowprops=dict(arrowstyle="-", lw=0.4, color=col, shrinkA=0, shrinkB=2.5))
    order = ["Eager", "Compile-on-first-use", "Ours", "AOT-all"]
    from matplotlib.lines import Line2D
    hs = [Line2D([0], [0], color=sv.METHOD_COLOR["Eager"], lw=0.8)] + [handles[n] for n in order[1:]]
    fig.legend(hs, [n.replace("-on-first-use", " on first use") for n in order], loc="upper center", bbox_to_anchor=(0.56, 1.0), ncol=4, frameon=False, fontsize=6.8,
               handlelength=1.3, columnspacing=0.9, handletextpad=0.4, borderaxespad=0.1)
    fig.text(0.012, 0.50, "Cumulative time $-$ Eager (s)", rotation=90, va="center", ha="left", fontsize=7.5)
    sv.save(fig, "fig_replay")
    for r in summary:
        print(r["panel"], r["arm"], r["n_processes"], r["mean_total_s"], r["ratio_to_eager"], r["first_crossing_request"],
              r["persistent_breakeven_request"], r["n_sign_changes"])


if __name__ == "__main__":
    main()
