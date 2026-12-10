# Result tables of the allocator-cap, H200 and tail-latency studies

This note lists the result files of the allocator-cap study (Appendix F), the H200 studies (Appendix E) and the tail-latency replay (Appendix D) of the paper, what each holds and what was left out.

`results/S4X/{x2,x2b,x2b_probe,X7}/` (1472 files, 22.3 MB): the folder names are the ones the
verdict scripts (`code/scripts/m1234_verdict_S4X_X2.py`, `..._X2b.py`) and `docs/internal_sources.md` already refer to.
All files are text (csv, tsv-like, json, jsonl, txt). Paths are relative or placeholders (`<REPO>/...`, `<P24_CACHE>`, `<P24_ENV>`), host names / node names / job numbers /
GPU UUIDs are removed (`<node>`, `GPU-<uuid>`), Chinese text is translated. Numbers are untouched.

## results/S4X/x2/  (Appendix F, allocator cap 16 GiB with the default allocator; Table VII row 14; Table VIII "allocator cap" row)
- `confirm/verdict/`: `verdict_x2.json`, `VERDICT_X2.txt` (overall FAILS; cap peaks 15.74-16.19 GiB for the judged cells, uncapped 19.94-21.90 GiB, time ratios 0.9975-1.0024,
  W5/B4 has 3 same-tier output differences), `cell_table.csv`, `process_table.csv`.
- `confirm/raw/{cap,uncap}/`: 36 processes (W2, W5 x arms Ours, B4, B1-AOT x 3 processes x cap/uncap): per-request table `*.csv`, `*.meta.json`, `*.x2.json` (torch allocator end state, OOM counts),
  `*.x2run.json`, `*.x2hash.csv` (output hashes), `*.x2items.csv`, `*.nvml.summary.json`, `*.nvml.window.json` (whole-process peak by NVML).
- `confirm/workload/`: the two N=300 streams (seed 132) and their hash list. Prompt text is DiffusionDB data and is copied verbatim (SHA-256 as listed).
- `dev/summary/`: development-block decision (`DEV_DECISION_main_20261119.txt`: C=16384 MiB, delta=1718 MiB), recommendation and tables.
- Not included: `confirm/verdict_wrongrec_1622/` (a first run of the verdict script with the wrong recommendation file, superseded; kept internally), `confirm/smoke/`, `dev/raw`, `dev/logs`, `dev/attempt1_*` (development runs, an aborted attempt), the
  `*_prep*.txt` preparation reports (hash lists of scripts, no results), `*.nvml.csv` (20 Hz GPU memory time series, 1.3 MB; its summary is included), `*.nvml.stop` (empty), `*.stderr.txt`, `logs/`, `.err/.out`.

## results/S4X/x2b/  (Appendix F re-measurement with expandable segments; Table VII row 14 "confirmed in a replication"; Table VIII "Allocator cap 16 GiB, expandable segments")
- `confirm/verdict/`: `verdict_x2b.json`, `VERDICT_X2b.txt` (HOLDS 4/4 cells; cap peaks 13.11-13.31 GiB, default-allocator uncapped reference 19.66-20.69 GiB, 900/900 compared requests bit-identical per cell, time ratios 0.9973-0.9990, delta=1882 MiB), `cell_table.csv`, `process_table.csv`.
- `confirm/raw/{cap,uncap,uncapxe}/`: 36 processes with the same file set as x2.
- `confirm/raw_report/trig/`: the 4 report-only processes with the default allocator under the same cap (W2/B4: 29 allocator failures and 5 of 300 images changed; the other three cells are clean).
- `confirm/workload/`: the two N=300 streams (seed 134) and hash list.
- `dev/summary/`: frozen values (`FROZEN_X2b.txt`), development decision and tables.
- `dev/raw/{B4_enfC10240_W5_p0,Ours_enfC10240_W2_p0}/`: the C=10240 MiB check mentioned at the end of Appendix F (binding cap: 56 allocator failures in each of the two processes), with `*.oomlog.jsonl`.
- Not included: other `dev/raw` and `dev/logs` cells (development runs), `dryrun/`, `smoke/`, `REPORT_X2b_prep.txt` (preparation report), `*.nvml.csv`, `*.nvml.stop`, `*.stderr.txt`, `logs/`.

## results/S4X/x2b_probe/  (Appendix F "Root cause: a refused cuDNN workspace"; Table VII row 14)
- `REPORT_X2b_probe.txt`: English translation of the probe report (29 allocator OOMs, each a 2306 MiB request from `Conv2d.forward`; expandable segments: peak reserved 21204 -> 12434 MiB; 300/300 bit-identical).
- `cells_table.txt`, `runs/W5_first31_seed132_B/compare.txt`: per-cell OOM counts, peaks and hash agreement.
- `runs/<trace>/<cell>/`: per-cell csv, meta, x2.json, x2hash, x2items; the `g_*` cells contain `oomlog.jsonl` (29 events of `alloc_bytes` = 2306 MiB, all at request 30).
- `workload/W5_first31_seed132_B.jsonl`: first 31 requests. The full 300-request stream used by `W5_full300` is byte-identical to `results/S4X/x2/confirm/workload/W5_N300_seed132_B.jsonl` (same SHA-256 `d6ff0bf1...`) and is not duplicated; `W5_only_idx30` was never used and is not included.
- Not included: `run_*.log`, per-cell `stdout/stderr/rc.txt`, `*.stderr.txt`.

## results/S4X/X7/  (Appendix E, H200 second platform; Table VI; Table VII row 13; Table VIII H200 rows)
Top level: `X7b_predictions_v1.csv` (per-shape predictions of the new-cell study; 499 data rows), `X7b_pred_vs_reference_check_v1.txt` (189/189 items consistent with the criteria document).
- `h200_job1/` (empty-cache rerun on node-local disk and the new-shape cost table): `analysis/` (`X7_report.txt` = English translation of the analysis report, `X7_verdicts.csv`, per-cell and per-process tables: X7a_cells/X7a_processes [24/24 empty-cache processes ok, original job had 5 failures], X7b_cells/processes/pad/breakeven/ratio_check, X7_anchor);
  `x7a/main/` and `x7b/{main,anchor}/` (per-process csv + meta.json).
- `h200_job2/` (offline AOT replay with prediction): `analysis/` (`X7c_report.txt`, `X7c_verdicts.csv` [H1 ratio 0.7597, H2 errors 1.52% / 1.89%], `X7c_cells.csv`, `X7c_procs.csv`), `pred/` (predictions + meta), `table/` (reduced cost table of 92 rows + meta),
  `build/` (pkg_manifest.json, build_*.json: 30 packages, 59.3 min), `measure/` (cold, aot_cold, aot_seq, inproc_seq per-shape measurements), `replay/raw/` (18 replay processes: B0, B1, B1-AOT x N=300/1000 x 3 processes).
- Not included: `env/` (node, job and driver dumps: node names and job numbers; the GPU model and driver version are in the reports), `logs/`, `stage_status.tsv`, `group_log.tsv`, `proc_log.tsv` (scheduler job numbers, node names),
  `smoke/` (port smoke test, summarised in `X7_report.txt`), `prewarm/` (cache pre-warm runs, not results), `MANIFEST_*.sha256`, `analysis_stdout.txt` (copy of the report), replay `dryrun/`, `*.stderr.txt`.
- The original H200 job is in `results/S4/h200` (below).

## Checks
- A grep for user names, absolute data/HPC/home paths, host and node names, job numbers and GPU UUIDs: 0 hits.
- CJK characters remain only inside DiffusionDB prompt text in `*/workload/*.jsonl` (verbatim data, same treatment as `results/S3/workload`).
- All 707 `.json` files and all `.jsonl` lines parse.

## results/S4/h200  (Appendix E, original H200 job; Table VI first rows; Table VII row 13)
`results/S4/h200/` (91 files, ~1.0 MB). Text only; paths, host/node names, job numbers and GPU UUIDs replaced by placeholders (`<HPC_PATH>`, `<node>`, `GPU-<uuid>`); Chinese report translated line by line (same line numbers as the original); numbers untouched.
- `analysis/H200_repro_report.txt`: English translation of the analysis report (equivalence 8/8 cells pass, steady-state C1+G1 vs E0 2.748x / 1.525x with 4090 1.315x / 1.173x alongside, first-request ordering, break-even counts n* incl. line 34 `356.6 / 301.0` and line 40 `331.0 / 131.2`). `H200_repro_table.csv` (all numbers behind it), `summary_h200.csv` (per-arm/cell summary, incl. break-even columns).
- `analysis/process_status_table.csv`: derived for this release from the 40 per-process CSVs (arm, cell, process, cold tier, ok/fail, median steady wall time, first request); it makes the failure count checkable: 24 empty-cache processes, 5 failed (C1: 2, C1+G1: 3), 16 disk-cache and all E0/G1 processes ok. (The original report only says "non-ok rows: 5".)
- `main/`: 40 per-process tables `<arm>_<cell>_p<k>.csv` + `.meta.json` (software versions, code hashes, cache-dir kind, error text of the 5 failed processes) and `driver_log.jsonl` (per-process driver record).
- `equiv/`: the four equivalence summaries (`E0/G1/C1/C1+G1.json`).
- `env/gpu.csv` (GPU model, driver version, memory), `env/gpu_clock_log.csv` (clock/utilisation log during the run).
- Not included: `logs/`, `.out/.err`, `stage_status.tsv`, `prewarm/` (cache pre-warm runs, not results), `equiv/*.pt` (four 25 MB tensors), `env/job_info.txt` and `env/nvidia_smi*.txt` (node names, job numbers, user IDs), submit scripts. The node-local-disk rerun (0 of 24 failures, first request 19-25% faster) is in `results/S4X/X7/h200_job1/analysis/X7_report.txt` (see above) and `X7a_cells/X7a_processes`.
- No CJK characters; all json/jsonl parse.

## results/S5/queueing  (Appendix D, "One-time costs reappear as tail latency", post hoc)
- `queueing_runs.csv` (one row per source, stream, method, process, load and arrival seed) and `queueing_summary.csv` (medians and ranges over processes and seeds), written by
  `python -m p24.paper.queueing_replay` from `results/S5/paper_v8/replay_cumulative.csv` (CPU, seconds, deterministic); `fig_queueing.pdf/.png` is the corresponding figure (not in the paper).
- Method: per-request service times are the differences of the cumulative service times of the real replays; arrivals are Poisson at rho = 0.5 and 0.8 of eager's capacity on the same stream,
  20 arrival seeds shared by all methods; one first-come-first-served server; service times are assumed not to depend on arrivals (no batching). Warm-disk B1 and online cache use the three
  processes of `x5`, eager and AOT-all those of `x9`, both on the same N = 10^4 stream.
