"""Bounds on the compile-or-eager oracle (Eq. 2) at warm disk cache, post hoc and CPU only.

The oracle knows every shape's request count and chooses compile (C) or eager (E) per shape; compiled
components are shared across shapes, so its total depends on which shapes are compiled together.
  * Feasible solution: coordinate descent from all-compile and from all-eager (as oracle() in ceiling_S4X.py).
  * Upper bound on the saving: an integer program over shapes x_s and shared components y_k (x_s <= y_k for
    every component k of s) that charges each component's first compilation at its cheapest value over the
    shapes that need it. Every true compile set costs at least this much, so the program's optimum is a lower
    bound on the oracle total, i.e., an upper bound on the oracle's saving over B1.
Same cost table, addendum, traces and tier rule as code/scripts/ceiling_S4X.py.

Run from the repository root:  python code/scripts/oracle_upper_bound_S5.py   (about one minute)
Output: results/S5/oracle_bound/{oracle_bound_per_seed.csv, oracle_bound_milp_summary.csv}
"""
import collections
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from p24.policy.base import component_keys, shape_of  # noqa: E402
from p24.sim import addendum as ADD  # noqa: E402
from p24.sim.simulator import read_trace  # noqa: E402

CT = ADD.load_with_addendum(pd.read_csv(ROOT / "results/S2/cost_table/merged/cost_table.csv"),
                            ADD.read_addendum(ROOT / "results/S3/cost_addendum/cost_addendum.csv"))
RAW = pd.read_csv(ROOT / "results/S3/sim_eval/main_raw.csv")
RAW = RAW[(RAW.cold == "disk") & (RAW.status == "ok")]
OUT = ROOT / "results/S5/oracle_bound"


def tier(s, first):
    return "cold_diskcache" if s == first else "inproc_diskcache"


def total_selective(counts, order, comp, first):
    """Total time with shapes in `comp` compiled (component costs charged to the first compiled shape) and the rest eager."""
    tot, keys = 0.0, set()
    for s in order:
        n = counts[s]
        if s in comp:
            ot = CT.one_time("C1", s, tier(s, first))
            tot += n * CT.steady_s("C1", s) + ot.resid_s
            for c, k in component_keys(s).items():
                if k not in keys:
                    keys.add(k)
                    tot += ot.fc[c]
        else:
            tot += n * CT.steady_s("E0", s) + CT.one_time("E0", s, tier(s, first)).total_s
    return tot


def coordinate_descent(counts, order, first):
    best = None
    for start in (set(order), set()):
        cur = set(start)
        t = total_selective(counts, order, cur, first)
        improved = True
        while improved:
            improved = False
            for s in order:
                cand = cur ^ {s}
                tc = total_selective(counts, order, cand, first)
                if tc < t - 1e-12:
                    cur, t, improved = cand, tc, True
        best = t if best is None else min(best, t)
    return best


def milp_lower_bound(counts, order, first):
    keys, base, cx = {}, 0.0, []
    for s in order:
        n = counts[s]
        ot = CT.one_time("C1", s, tier(s, first))
        comp = n * CT.steady_s("C1", s) + ot.resid_s
        eag = n * CT.steady_s("E0", s) + CT.one_time("E0", s, tier(s, first)).total_s
        base += eag
        cx.append(comp - eag)
        for c, k in component_keys(s).items():
            keys[k] = min(keys.get(k, np.inf), ot.fc[c])
    kl = list(keys)
    ns, nk = len(order), len(kl)
    rows = []
    for i, s in enumerate(order):
        for k in component_keys(s).values():
            r = np.zeros(ns + nk)
            r[i], r[ns + kl.index(k)] = 1, -1
            rows.append(r)
    res = milp(np.array(cx + [keys[k] for k in kl]), constraints=LinearConstraint(np.array(rows), -np.inf, 0),
               integrality=np.ones(ns + nk), bounds=Bounds(0, 1))
    if res.status != 0:
        raise RuntimeError(res.message)
    return base + res.fun


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for wl in ("W2", "W4", "W5"):
        for N in (1000, 10000):
            for seed in range(100, 110):
                sh = [shape_of(r) for r in read_trace(ROOT / f"results/S3/workload/eval_traces/{wl}_N{N}_seed{seed}_B.jsonl")]
                counts, order = collections.Counter(sh), list(dict.fromkeys(sh))
                x = RAW[(RAW.workload == wl) & (RAW.N == N) & (RAW.seed == seed)].set_index("variant").service_s
                b1 = float(x["B1"])
                recon = total_selective(counts, order, set(order), sh[0])
                local = coordinate_descent(counts, order, sh[0])
                lb = milp_lower_bound(counts, order, sh[0])
                rows.append(dict(workload=wl, N=N, seed=seed, b1_sim=b1, b1_recon_abs_err=abs(recon - b1), oracle_local=local,
                                 milp_lb=lb, saving_local_pct=(b1 - local) / b1 * 100, saving_upper_pct=(b1 - lb) / b1 * 100))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "oracle_bound_per_seed.csv", index=False)
    s = d.groupby(["workload", "N"]).agg(b1_recon_abs_err_max=("b1_recon_abs_err", "max"),
                                         saving_local_mean=("saving_local_pct", "mean"), saving_local_min=("saving_local_pct", "min"),
                                         saving_upper_mean=("saving_upper_pct", "mean"), saving_upper_max=("saving_upper_pct", "max"),
                                         seeds_upper_ge_2pct=("saving_upper_pct", lambda v: int((v >= 2).sum()))).reset_index()
    s.to_csv(OUT / "oracle_bound_milp_summary.csv", index=False)
    print(s.to_string())


if __name__ == "__main__":
    main()
