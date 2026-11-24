#!/usr/bin/env python3
"""Build the compact inputs of fig_replay.py from the raw per-request CSV files of the real replays.

The raw directories (results/S4X/x5/real/raw, x8/real/raw, x9/real/raw; 36 MB with logs) are not part of the repository.  Anyone who has
them can regenerate the two small tables that the repository ships:

    results/S5/paper_v8/replay_cumulative.csv   source,policy,stream,process,idx,cum_s     cum_s = t_end_s[i] - t_start_s[0]
    results/S5/paper_v8/replay_service_s.csv    source,policy,stream,process,service_s    'service_s' of the process meta file

    python -m p24.paper.figs_v8.extract_replay_cumulative --raw-root <dir holding x5/real/raw, x8/real/raw, x9/real/raw> [--out results/S5/paper_v8]

Same checks as the original loader: every request has status ok, and the last cumulative value equals the meta service_s (1e-6 s).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

# (source dir, policy file prefix, stream, processes) exactly as plotted by fig_replay.py (arms of both panels + the two bridge processes)
SERIES = [
    ("x8", pol, "W2_N1000_seed135_B", (0, 1, 2)) for pol in ("B0", "B1", "Ours")
] + [
    ("x9", "B0", "W2_N10000_seed133_B", (0, 1, 2)), ("x9", "B1-AOT", "W2_N10000_seed133_B", (0, 1, 2)),
    ("x5", "B1", "W2_N10000_seed133_B", (0, 1, 2)), ("x5", "Ours", "W2_N10000_seed133_B", (0, 1, 2)),
    ("x9", "B1", "W2_N10000_seed133_B", (3,)), ("x9", "Ours", "W2_N10000_seed133_B", (3,)),
]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw-root", required=True, type=Path)
    ap.add_argument("--out", default=Path("results/S5/paper_v8"), type=Path)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "replay_cumulative.csv", "w", newline="") as fc, open(a.out / "replay_service_s.csv", "w", newline="") as fs:
        wc, ws = csv.writer(fc), csv.writer(fs)
        wc.writerow(["source", "policy", "stream", "process", "idx", "cum_s"])
        ws.writerow(["source", "policy", "stream", "process", "service_s"])
        for d, pol, stream, procs in SERIES:
            for p in procs:
                path = a.raw_root / d / "real/raw" / f"{pol}_{stream}_p{p}.csv"
                rows = list(csv.DictReader(open(path, newline="")))
                assert all(r["status"] == "ok" for r in rows), path
                t0 = float(rows[0]["t_start_s"])
                cum = [float(r["t_end_s"]) - t0 for r in rows]
                svc = json.loads(path.with_suffix(".meta.json").read_text())["service_s"]
                assert abs(cum[-1] - svc) < 1e-6, (path, cum[-1], svc)
                for i, c in enumerate(cum):
                    wc.writerow([d, pol, stream, p, i, repr(c)])
                ws.writerow([d, pol, stream, p, repr(float(svc))])
    print("wrote", a.out / "replay_cumulative.csv", a.out / "replay_service_s.csv")


if __name__ == "__main__":
    main()
