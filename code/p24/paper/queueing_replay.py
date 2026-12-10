#!/usr/bin/env python3
"""Tail latency under queueing, computed from the published per-request real-replay traces.  CPU only, deterministic.

Question: if requests arrive as a Poisson process and one serving process handles them first-come-first-served, how much
queueing delay do the one-off compilation costs of each policy cause?

    python -m p24.paper.queueing_replay [--out DIR] [--fig-dir DIR] [--no-fig]

Input  (read only): <PROJ_ROOT>/results/S5/paper_v8/replay_cumulative.csv   columns source,policy,stream,process,idx,cum_s
        cum_s = t_end_s[idx] - t_start_s[0]: the cumulative service time of one process up to and including request idx.
        The clock starts when the first request of the process is issued, so idx = 0 contains the first-request cost
        (compilation / graph capture / cache loading that happens inside the request) but NOT interpreter start-up or
        model loading, which happen before t_start_s[0].
Output <PROJ_ROOT>/results/S5/queueing/ (default): queueing_runs.csv (one row per source/stream/policy/process/rho/seed),
        queueing_summary.csv (median and min-max over processes x seeds), and, unless --no-fig, fig_queueing.{pdf,png}.

Model
  * service time of request i:        s_i = cum_i - cum_{i-1}, s_0 = cum_0.
  * arrivals: Poisson, rate lambda = rho / mean(s of Eager (B0) over all requests of all B0 processes of the same stream),
    rho in {0.5, 0.8}.  Seeds 0..19; for a given (source, stream, rho, seed) ALL policies and processes share the same
    arrival sequence (common random numbers).  First arrival = first exponential gap after t = 0.
  * single server, FIFO, service time unaffected by arrivals (no batching, one process executes requests one after another):
        f_i = max(a_i, f_{i-1}) + s_i,   response r_i = f_i - a_i.
    Implemented in closed form f_i = S_i + max_{j<=i}(a_j - S_{j-1}), S_i = cumulative service, so no Python loop is needed.
  * effective load rho_eff = rho * mean(s of this process) / mean(s of Eager); rho_eff >= 1 means the queue is unstable (the
    response time grows with the position in the stream, so the reported tail of a finite replay is a lower bound of what
    a longer stream would show).
  * Eager reference of source x5 (which has no B0 runs) = B0 of the same stream from source x9 (the pairing used in the paper).
Reported per run: mean, p50, p95, p99, max response time and the share of requests with response > 1 s.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

RHOS = (0.5, 0.8)
SEEDS = tuple(range(20))
SLO_S = 1.0
METRICS = ("mean_s", "p50_s", "p95_s", "p99_s", "max_s", "frac_gt_1s")
EAGER = "B0"
DISPLAY = {"B0": "Eager", "B1": "Compile-on-first-use", "Ours": "Ours", "B1-AOT": "AOT-all"}


def project_root() -> Path:
    env = os.environ.get("PROJ_ROOT")
    return Path(env) if env else Path(__file__).resolve().parents[3]


def service_times(df: pd.DataFrame) -> dict:
    """{(source, policy, stream, process): np.ndarray of per-request service times} from the cumulative table."""
    out = {}
    for key, g in df.sort_values("idx").groupby(["source", "policy", "stream", "process"], sort=True):
        cum = g["cum_s"].to_numpy(dtype=np.float64)
        assert (g["idx"].to_numpy() == np.arange(len(g))).all(), key
        s = np.diff(cum, prepend=0.0)
        assert (s > 0).all(), key
        out[key] = s
    return out


def arrivals(n: int, rate: float, seed: int) -> np.ndarray:
    """Poisson arrival times: cumulative sum of exponential gaps drawn with default_rng(seed)."""
    gaps = np.random.default_rng(seed).exponential(1.0 / rate, size=n)
    return np.cumsum(gaps)


def fifo_response(a: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Response times of a single FIFO server: f_i = max(a_i, f_{i-1}) + s_i  (closed form via a running maximum)."""
    cs = np.cumsum(s)
    f = cs + np.maximum.accumulate(a - (cs - s))
    return f - a


def run_metrics(r: np.ndarray) -> dict:
    return {"mean_s": float(r.mean()), "p50_s": float(np.percentile(r, 50)), "p95_s": float(np.percentile(r, 95)),
            "p99_s": float(np.percentile(r, 99)), "max_s": float(r.max()), "frac_gt_1s": float((r > SLO_S).mean())}


def eager_mean_service(svc: dict, source: str, stream: str):
    """Mean service time of Eager over all requests of all B0 processes of the stream (own source first, else any)."""
    for src in (source, *sorted({k[0] for k in svc if k[1] == EAGER and k[2] == stream})):
        arr = [v for k, v in svc.items() if k[0] == src and k[1] == EAGER and k[2] == stream]
        if arr:
            return float(np.concatenate(arr).mean()), src
    raise KeyError(f"no Eager runs for stream {stream}")


def simulate(svc: dict) -> pd.DataFrame:
    rows = []
    cache = {}
    for (source, policy, stream, process), s in sorted(svc.items()):
        eager_mean, ref_src = eager_mean_service(svc, source, stream)
        for rho in RHOS:
            rate = rho / eager_mean
            for seed in SEEDS:
                n = len(s)
                key = (stream, rho, seed, n)          # common random numbers: same arrivals for every policy / process
                if key not in cache:
                    cache[key] = arrivals(n, rate, seed)
                m = run_metrics(fifo_response(cache[key], s))
                rows.append({"source": source, "stream": stream, "policy": policy, "process": process, "rho": rho,
                             "seed": seed, "n_requests": n, "eager_ref_source": ref_src, "lambda_per_s": rate,
                             "mean_service_s": float(s.mean()), "first_service_s": float(s[0]),
                             "rho_eff": rho * float(s.mean()) / eager_mean, **m})
    out = pd.DataFrame(rows)
    out["diverged"] = out["rho_eff"] >= 1.0
    return out


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (source, stream, policy, rho), g in runs.groupby(["source", "stream", "policy", "rho"], sort=True):
        row = {"source": source, "stream": stream, "policy": policy, "rho": rho, "n_processes": g["process"].nunique(),
               "n_seeds": g["seed"].nunique(), "n_requests": int(g["n_requests"].iloc[0]),
               "rho_eff_median": g["rho_eff"].median(), "rho_eff_min": g["rho_eff"].min(), "rho_eff_max": g["rho_eff"].max(),
               "diverged": bool(g["diverged"].all()), "first_service_s_median": g["first_service_s"].median()}
        for m in METRICS:
            row[m + "_median"], row[m + "_min"], row[m + "_max"] = g[m].median(), g[m].min(), g[m].max()
        rows.append(row)
    return pd.DataFrame(rows)


def make_figure(summ: pd.DataFrame, fig_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
                         "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 7.5, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 7, "pdf.fonttype": 42, "axes.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False})
    # panel -> list of (label, source, policy); warm panel uses x5 for B1/Ours exactly as the replay figure of the paper
    panels = [("Empty caches, $N=10^3$", [("Eager", "x8", "B0"), ("B1", "x8", "B1"), ("Ours", "x8", "Ours")]),
              ("Warm disk cache, $N=10^4$", [("Eager", "x9", "B0"), ("B1", "x5", "B1"), ("Ours", "x5", "Ours"),
                                             ("AOT-all", "x9", "B1-AOT")])]
    marks = {0.5: ("o", "#0072B2"), 0.8: ("D", "#D55E00")}
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.6), sharey=True, gridspec_kw={"width_ratios": [3, 4]})
    for ax, (title, arms) in zip(axes, panels):
        for rho, (mk, col) in marks.items():
            xs, med, lo, hi = [], [], [], []
            for i, (_, src, pol) in enumerate(arms):
                r = summ[(summ.source == src) & (summ.policy == pol) & (summ.rho == rho)].iloc[0]
                xs.append(i + (0.12 if rho == 0.8 else -0.12))
                med.append(r.p99_s_median)
                lo.append(r.p99_s_median - r.p99_s_min)
                hi.append(r.p99_s_max - r.p99_s_median)
            ax.errorbar(xs, med, yerr=[lo, hi], fmt=mk, color=col, ms=3.2, lw=0.6, capsize=1.2,
                        label=rf"$\rho={rho}$")
        ax.set_yscale("log")
        ax.set_ylim(0.4, 4000)
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels([a[0] for a in arms])
        ax.set_xlim(-0.5, len(arms) - 0.5)
        ax.set_title(title, pad=2)
        ax.grid(axis="y", color="#e6e6e6", lw=0.4)
    axes[0].set_ylabel("p99 response (s)")
    axes[1].legend(frameon=False, loc="upper right", handletextpad=0.2, borderaxespad=0.1)
    fig.tight_layout(pad=0.3, w_pad=0.5)
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "fig_queueing.pdf", metadata={"CreationDate": None})
    fig.savefig(fig_dir / "fig_queueing.png", dpi=300)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    root = project_root()
    ap.add_argument("--inp", type=Path, default=root / "results/S5/paper_v8/replay_cumulative.csv")
    ap.add_argument("--out", type=Path, default=root / "results/S5/queueing")
    ap.add_argument("--fig-dir", type=Path, default=None, help="default: same as --out")
    ap.add_argument("--no-fig", action="store_true")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    runs = simulate(service_times(pd.read_csv(a.inp)))
    summ = summarize(runs)
    runs.to_csv(a.out / "queueing_runs.csv", index=False, float_format="%.9g")
    summ.to_csv(a.out / "queueing_summary.csv", index=False, float_format="%.9g")
    if not a.no_fig:
        make_figure(summ, a.fig_dir or a.out)
    cols = ["source", "policy", "rho", "n_processes", "rho_eff_median", "diverged", "p50_s_median", "p99_s_median",
            "p99_s_min", "p99_s_max", "frac_gt_1s_median"]
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.3f}".format):
        print(summ[cols].to_string(index=False))
    print("wrote", a.out / "queueing_runs.csv", a.out / "queueing_summary.csv")


if __name__ == "__main__":
    main()
