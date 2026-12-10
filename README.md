# When Do Compilation and CUDA Graphs Pay Off in Few-Step Diffusion Serving?

Code, raw result tables, and the paper source for the study *When Do Compilation and CUDA Graphs Pay Off in Few-Step
Diffusion Serving?* (authors: Kunlin Yang and Ibrahim (Abe) M. Elfadel;
`paper/main.pdf` is this version of the paper, 12 pages; LaTeX source in `paper/latex/`, entry file `main_v8.tex`).

## Quick check without a GPU (about 5 minutes after install)

After the installation below (it sets `PROJ_ROOT` and `PYTHONPATH`), from the repository root:

```bash
python -m p24.reproduce_main_figure --from-csv results/S3/sim_eval/main_raw.csv --out out_a && sha256sum out_a/fig_main_W2.png | cut -c1-16   # simulator comparison (paper Fig. 5); expect e6d8122a695c569a
python -m p24.paper.figs_v8.build_figs_v8 --out out_figs_v8 --compare                                                                          # redraw the eight paper figures, incl. the main result (Fig. 2)
python -m pytest -p no:cacheprovider -q $(grep -v '^#' code/tests/cpu_suite.txt | grep -v '^$' | sed 's#^#code/#')                           # CPU test suite
```

Measured on the development machine (Core i9-14900KF, Python 3.11, locked environment): 2.2 s, 6.6 s and 12.9 s, 22 s in total
(266 tests passed, 19 skipped because they need a GPU, 0 failed). Expect a few minutes on a slower machine. The second command
prints, per figure, whether the redrawn PDF is byte-identical to the one in the paper; see "Redrawing the paper figures" for the
matplotlib version that matters.

## One-sentence result

On one RTX 4090 with Stable Diffusion 1.5 + LCM-LoRA (fp16, 4 steps), in long-lived processes with a warm disk cache, a reuse-aware,
memory-budgeted online shape cache does **not** beat compiling every shape on first use (4.4% slower in simulation at 10^4 requests per process, 95% CI [4.3, 4.5]%, on 10 of 10
held-out seeds; even an oracle that knows every shape's future count and picks compile or eager per shape gains at most 1.02% on any seed by an integer-program upper bound; search finds 0.83%); the one clear real speed-up comes from
moving the one-time cost offline: ahead-of-time (AOT) packages take 0.890x eager's total service time at 10^3 requests per process
and 0.845x at 10^4 (0.760x on an H200), with the offline build excluded and amortized separately; the build pays only when it is shared by
many processes (about 87 at 10^3 requests, 6.3 at 10^4). Every number in the paper is traced to the result
tables in `results/` (see "Paper numbers, tables and figures" below). Criteria were specified in advance, parameters were tuned on development seeds
only, and all results use held-out seeds or unseen request streams; negative results are reported as they came out.

## Results in brief

* **Where the speed-up comes from.** At 512x512 (batch one), compilation cuts GPU kernel time by 20.7% (91.2 to 72.4 ms per request) and the
  number of kernels per request from 5134 to 3180, while the large operators (convolution, GEMM, attention) change by 0.4%; removing
  cuDNN layout conversions alone accounts for 81% of the net reduction. CUDA Graph capture removes host launch gaps, not kernels: it saves 4.4-5.7 ms per
  request, 1.2-1.4 times the derived GPU idle time (3.4-4.5 ms), which is 11.65% of a 256x256 request but 0.55% at 768x768 (batch four, CFG). On SD-Turbo the same split holds (non-large kernels give
  99% of the compilation saving).
* **Per-shape price.** At 512x512 (batch one), compilation with capture is 1.32x faster but costs 6.7 s (warm disk cache) to 41.3 s (empty cache) per
  shape and repays after 304 or 1826 requests; capture alone repays after 43.
* **Online cache.** Not better than compile on first use in long-lived warm-cache processes (above); the bound analysis below explains why.
* **Offline route.** AOT packages for 32 shapes (about 35 min to build): 0.423 of B1's time but only 0.985 of eager at N = 300 (target
  0.90 not met), 0.890 at N = 10^3 (CI [0.8895, 0.8907]), 0.845 at 10^4. A bounded set of 15 of 32 shapes (84% of prior requests) serves
  a fresh 10^3-request stream in 0.994 and 1.002 of the full set's time on W2 and W5, with 985 instead of 2096 s of build time.
* **Regimes.** From a warm disk cache, compile on first use breaks even with eager only near N of 3.5-4.3k on W2 and W5; from
  empty caches the online cache is a tie with eager (0.997) while compile on first use takes 4.44x eager's time (real replay, N = 10^3).
* **Memory, fidelity, validation.** Whole-process peaks reach about 20 GiB although the graph pools stay inside their 6.4 GiB budget; a
  16 GiB allocator cap breaks output bit-identity in one of four configurations, because cuDNN switches convolution algorithm; with
  expandable segments all four are bit-identical, but the cap is then not reached (see "Further attempts").
  GenEval scores of compiled, captured and AOT execution differ from eager by at most 0.0006. The initial simulator over-predicted
  every validation cell (up to 12.5%); the revised one predicts new replays within 2.26%.

## Why the online cache does not win in long-lived warm-cache processes

1. **What was tested.** Primary hypothesis: on a skewed multi-shape stream (W2), with 10^4 requests per process and a warm disk
   compile cache, our online reuse-aware cache is at least 2% faster than compiling every shape on first use (B1), on at least 8 of
   10 held-out seeds. Result: 4.4% *slower* on 10 of 10 seeds (95% CI [4.3, 4.5]%); a real 10^4 replay reproduced the ordering
   (4.5% behind B1). The hypothesis is not supported.
2. **Why.** From a warm disk cache a further shape compiles in about 4.4 s and then needs 16.5% less time, so almost every shape repays
   within a few hundred requests (break-even n* = 304 at 512x512 with capture). Waiting to see reuse before compiling therefore pays
   roughly one extra one-time cost per shape (the ski-rental regret).
3. **The ceiling.** B1's one-time cost saturates at about 139 s once all 32 shapes have appeared, which is 43.9% of its total time at
   10^3 requests but only 7.34% at 10^4 (0.79% at 10^5). An oracle that knows every shape's count and picks compile or eager per
   shape saves 0.83% over B1 at 10^4 on W2 by coordinate descent (0.78-0.80% on W4 and W5), and an integer program that charges each
   shared compiled component at its cheapest first-compile cost bounds the saving by 0.90% on W2 (at most 1.02% on any seed;
   `code/scripts/oracle_upper_bound_S5.py`, `results/S5/oracle_bound/`), so the 2% target was out of reach for compile-or-eager choices; this post-hoc analysis explains, but does not change, the outcome.
4. **Other attempts.** A revised admission rule, a background compile thread, a subprocess pre-warm and the official Inductor tuning
   recipe also did not help, for measured reasons; see "Further attempts and exploratory runs".
5. **Beyond the bound.** Gains need a faster steady state (the graph layer adds only about 1.7%) or removing the one-time cost from
   the request path, which is what the offline AOT route does. The bound is specific to warm caches and long-lived processes: from
   empty caches the policy avoids B1's 4.44x loss (it ties eager), which is an avoided loss, not a speed-up.

## Further attempts and exploratory runs

Each item below is mentioned in the paper (appendix on online policy, memory and the failure catalogue) besides the main tests. One line
of result each, with the repository files that hold it. Files named "internal report, not published" are working reports (mostly in
Chinese) that are not part of this repository; their SHA-256 prefixes are in `docs/internal_sources.md`.

| attempt | result (numbers as in the paper) | files in this repository |
|---|---|---|
| Revised admission rule ("v3": admit a shape only inside an affordable zone of a posterior reuse estimate) | Averages 1.047x B1's time on ten held-out seeds (simulation; target met on none): a rule blind to N compiles too early at 10^3 (5-17% loss) or too late at 10^4 (2-4% loss); halving the threshold gains at 10^4 (0.918 vs 0.937) but loses at 10^3 (1.011). | Parameters `results/S4P/v3/policy_params_v3.json`, `policy_params_v3_flat.json`, `params_prereg.json`; real replay arm `v3` at N = 300 in `results/S4P/p3/real_validation/measured_processes.csv`; ten-seed table: internal report, not published |
| Background compile thread | Would reach 0.9419 of B1 on W2 at 10^4 in simulation if eager requests slowed by at most 10%; on the GPU they slow by 8.6x extra (about 9.6x normal time; threshold 0.3) because of interpreter-lock contention, which re-simulates to 0.9983: no gain (switch interval 0.05 instead of 5 ms only lowers it to 3.5). | Internal report, not published (the failed test is listed in the paper's hypothesis table, `paper/latex/main_v8_appendix.tex`) |
| Subprocess pre-warm | Avoids the lock, but the serving process still blocks about 5.8 s loading the result: 1.0066 of B1 from the disk tier; from empty caches 0.8145 of B1 but 1.031 of our policy (exploratory). | Internal report, not published |
| Inductor max-autotune (coordinate-descent) recipe | Steady state 2.95-5.22% faster, but each new process pays 37-60 s more on the first request per shape (a lost `found_by_coordesc` flag, a known upstream issue, makes it re-run on 102 of 203 kernels); a configuration-only workaround cuts the warm first request to 6.5-15.3 s, yet on real replays at N = 300 B1 with the recipe still takes 1.088x plain B1 (CI [1.069, 1.114]; threshold 0.975). | Steady-state screening and confirmation `results/S3/accel/` (`confirm/X_confirm_result.csv`, `screen/`, `sensitivity/`); real replay arm `B1-R` in `results/S4P/p3/real_validation/measured_processes.csv` |
| First memory recipe (caching-allocator cap of 16 GiB with the default allocator) | Peaks 15.7-16.2 GiB instead of 19.9-21.9 GiB, no crash, time ratios 0.9975-1.0024, but one of four configurations (capture on first use, W5, request 30, the largest shape) changes its output: under the cap cuDNN cannot allocate a 2306 MiB workspace (29 allocator failures) and silently switches convolution algorithm. Not supported. A memory model refitted with per-shape terms met its criterion in 4 of 13 cells. | `results/S4/mem_43b/fit/verdict.json` (model refit); cap runs: `results/S4X/x2/` (per-process tables and verdict); root-cause probe: `results/S4X/x2b_probe/` |
| Revised memory recipe (same cap with expandable allocator segments) | Re-measured on a new stream: 4 of 4 configurations bit-identical over 900 requests each, no allocator failure, peaks 13.1-13.3 GiB (vs 19.7-20.7 uncapped), time ratios 0.997-0.999; the cap itself is then never reached (insurance only), and bit-identity under a binding cap is not shown (a cap of 10 GiB reproduces the switch). | `results/S4X/x2b/` (per-process tables, verdict, the 10 GiB check under `dev/raw/`) |
| Initial vs revised simulator | The initial simulator over-predicted every validation cell (up to 12.5%; criterion 10%) because it lacked in-process one-time costs, which penalizes compilation and so makes the negative online result conservative; the revised cost model predicts new replays within 2.26% (empty caches: over-prediction by 4.3-13.0%). | First: `results/S3/real_validation/error_table.csv`, `verdict.json`; revised cost table `results/S4P/p3/cost_v2/` (`cost_table_v2.csv`, `cell_diff_vs_v1.csv`); new replays `results/S4P/p3/real_validation/`, `results/S4P/p5d/verdict/d123_verdict.json` |
| AOT packages combined with CUDA Graph capture | Capture of a package fails at CFG shapes (each package call queries the event recorded by its previous call; with CFG the text encoder is called twice per capture). Follow-up probe: capturing only the UNet package, once per capture, relaxed capture mode, or loading it single-threaded gives bit-identical images but gains only 0.2-2.2% in steady state; AOT arms in the paper therefore run without capture. Exploratory. | `results/S5/probe_aot_g1/` (`verdict.txt`, `summary.csv`, `summary.json`, `M4_introspection.json`); probe code `code/scripts/probe_aot_g1_S5.py` |

## Hardware and software

See `docs/hardware_software.md`. Main platform: Intel Core i9-14900KF, 62 GB RAM, one NVIDIA GeForce RTX 4090
(24 GB, driver 535.309.01), Ubuntu 24.04, Python 3.11, torch 2.9.1+cu126, diffusers 0.35.2. CPU-only parts
(figures, tables, simulator, tests) run on any Linux machine with Python 3.11 and ~8 GB of RAM; only
`--quick` and the real-GPU experiments need a GPU. Timing claims are only valid on the platform they were
measured on; the H200 replay in the paper is reported separately and never mixed with 4090 numbers (`results/S4/h200/`, `results/S4X/X7/`; see `docs/extra_results.md`).

## Install (from the lock files)

```bash
python3.11 -m venv .venv && source .venv/bin/activate      # or: conda create -n p24 python=3.11
pip install --extra-index-url https://download.pytorch.org/whl/cu126 -r env/lock_p24_diff.txt   # exact versions
# env/requirements_p24_diff.txt = direct dependencies with ranges; env/constraints.txt = constraints used when resolving
export PROJ_ROOT=$PWD                                      # required: frozen code reads data paths relative to it
export PYTHONPATH=$PWD/code                                # the packages are `p24` and `scripts` under code/
```

The torch wheel comes from the PyTorch cu126 index, hence `--extra-index-url`.

## Reproduce the simulator comparison (three layers)

The main result of the paper (Fig. 2) and all other figures are redrawn from the stored results by
`python -m p24.paper.figs_v8.build_figs_v8` (see "Redrawing the paper figures"). The three layers below recompute the simulator
comparison behind Fig. 5 at increasing depth.

All commands run from the repository root with `PYTHONPATH=$PWD/code`.

| layer | command | needs | expected time |
|---|---|---|---|
| (a) redraw from the raw table | `python -m p24.reproduce_main_figure --from-csv results/S3/sim_eval/main_raw.csv --out out_a` | CPU | seconds |
| (b) re-run the request-level simulator | `python -m p24.reproduce_main_figure --out out_b --procs 4` | CPU, frozen cost table, evaluation traces (below) | about 3 to 11 min (4 to 8 processes) |
| (c) real-GPU scaled-down check | `python -m p24.reproduce_main_figure --quick` | one 24 GB GPU, model weights (below) | <= 15 min target, from an empty compile cache |

* Layer (b) writes `out_b/main_raw.csv` and `out_b/compare_vs_frozen.json`: every column except wall-clock
  columns must equal the frozen `results/S3/sim_eval/main_raw.csv` (`n_mismatch_cells = 0`). PNG bytes are only
  identical in the original environment (the reference SHA-256 prefix of `fig_main_W2.png` is `e6d8122a695c569a`).
* Evaluation traces: the 128 traces with N <= 1000 ship with the repository (`results/S3/workload`).
  The 125 larger ones (N = 10^4, 10^5) are rebuilt with `python -m scripts.rebuild_traces` after placing the DiffusionDB
  metadata at `data/diffusiondb/metadata.parquet` (see `docs/DATASET.md`); the script uses the frozen generator and checks
  every trace against `results/S3/workload/sha256_manifest.txt` (about 1 min). The simulator never reads prompt text.
* `--quick` loads the fused SD1.5 + LCM-LoRA model; see "Models" below. It compares the prediction of the frozen
  cost-table model with a measured scaled-down trace; the pass criteria (for example predicted vs measured total service
  time within 15%, GPU memory hard cap 14 GB) are listed at the top of `code/scripts/reproduce_quick_S4.py`.
  It needs the fused model at `data/models/sd15_lcm_fused/` and writes temporary compile caches under `tmp/`
  (deleted afterwards). Other GPU scripts keep compile caches under `cache/p24/` unless `P24_CACHE` is set.
  Note: the recorded run (2026-11-24) used `--out` with an absolute path; a relative `--out` failed in an earlier attempt
  because the serving sub-processes run in another working directory. The script now resolves `--out` to an absolute
  path (one line, `code/scripts/reproduce_quick_S4.py`, after the recorded run; criteria and computation unchanged).

## Reproduction check in a fresh environment (2026-11-23/24)

A clean copy of this repository and a new environment built from `env/lock_p24_diff.txt` were checked with the commands
above: CPU tests 0 failures; layer (a) PNG SHA-256 prefix `e6d8122a695c569a`; paper numbers built twice with identical
outputs; 125 traces rebuilt, 253/253 match the manifest; layer (b) 7800/7800 rows, `n_mismatch_cells = 0`
(`results/S5/fresh_env/compare_vs_frozen_v3.json`); layer (c) `--quick` on the RTX 4090 from an empty compile cache: all
criteria pass, wall time 259 s, steady-state latency within 1.6% of the frozen cost table, predicted vs measured
total time within 7.5%, peak reserved memory 4976 MB (`results/S5/gpu_block_1124/quick_fresh_1124/`). The measured
ordering of eager and our policy on this 60-request trace was reversed relative to the prediction (6.600 s vs 6.621 s, 0.3%);
this criterion is report-only.

The v8 figure scripts and the sync of the paper sources were checked afterwards in this export (CPU suite 266 passed, 19 skipped,
0 failed; the eight paper figures regenerate byte-identically with matplotlib 3.9.2, see below).

## Tests

`tests/cpu_suite.txt` lists the CPU-only tests that do not need data outside this repository:

```bash
# from the repository root (scripts and tests resolve data paths relative to it)
python -m pytest -p no:cacheprovider $(grep -v '^#' code/tests/cpu_suite.txt | grep -v '^$' | sed 's#^#code/#')
```

## Paper numbers, tables and figures

`python -m p24.paper.build_all` regenerates the registry CSVs, the number macros used by the paper (`paper/paper/numbers.tex`)
and the tables and figures of the earlier draft (`paper/paper/`) from the result tables, and prints one SHA per output. Numbers in the
paper text are either such macros, traced to a result file (`paper/paper/numbers_manifest.csv`: macro, value, source file, selector,
generating script), or written `\tn{...}` under a `% src:` comment that names the result file.
Further scripts: `code/scripts/regime_fig_v2_S5.py` (regime map), `code/scripts/ceiling_S4X.py` (kernel breakdown and ceiling), `code/scripts/oracle_upper_bound_S5.py` (oracle bound; needs the N = 10^4 traces),
`code/scripts/analyze_rare_evict_S5.py` (rare shapes and evictions). Build the paper with
`cd paper/latex && tectonic -X compile --outdir <dir> main_v8.tex` (or any XeLaTeX/LuaLaTeX with IEEEtran and the TeX Gyre Termes font;
the appendix is `main_v8_appendix.tex`, the two tables are `tab_modes_v8.tex` and `tab_main_v8.tex`, the bibliography `refs_v8.bib`).
Tables I and II take their numbers from the small extracts in `results/S5/paper_v8/` (`config_costs.csv`, `main_comparison.csv`,
`main_comparison_long.csv`, `policy_ablation.csv`). Comments `% src:` in the paper sources name the result files behind each number;
a few cite internal working reports and are written `internal:INT-xx` (see `docs/internal_sources.md`).

## Redrawing the paper figures

`python -m p24.paper.figs_v8.build_figs_v8 --out out_figs_v8 --compare` regenerates the eight figures of the paper
(`fig_framework_col`, `fig_regime_col`, `fig_cost`, `fig_kernels`, `fig_policy`, `fig_replay`, `fig_regime`, `fig_qualitative`) on the CPU in about 7 s, one sub-process per script in `code/p24/paper/figs_v8/` (each also runs alone, for example
`python -m p24.paper.figs_v8.fig_cost_v8`); `--compare` renders the new and the shipped PDFs (`paper/latex/figs_v8/`) at 150 dpi and
prints the pixel difference. `--out paper/latex/figs_v8` refreshes the shipped copies in place. Style and palette: `code/p24/paper/style_v8.py`.

* Inputs read from `results/`: `S2/cost_table/merged/cost_table.csv`, `S3/sim_eval/main_raw.csv`, `S4X/regime/regime_grid.csv` and
  `regime_realpoints.csv`, `S5/regime_v2/regime_realpoints_add_S5.csv`, `S4X/ceiling/kernel_breakdown.csv`, and the verdict files of the
  real replays (`S4X/x5`, `x8`, `x9`).
* Two figures use small extracts of larger raw data that is not distributed. **Replay figure:** the cumulative service time of every
  plotted process (`results/S5/paper_v8/replay_cumulative.csv`, `replay_service_s.csv`, 8 MB; built from the per-request CSV files of the
  real replays, 36 MB with logs, by `code/p24/paper/figs_v8/extract_replay_cumulative.py`, which anyone holding the raw directories can
  run). **Qualitative figure:** the nine shown images (three GenEval prompts, eager / compile+capture / AOT, 512x512) in
  `results/S5/paper_v8/qualitative_images/` and the metrics table `paper/latex/figs_v8/qualitative_metrics.csv`; PSNR and maximum
  difference printed on the figure are recomputed from the images. `fig_qualitative.py` runs the full computation (all 2212 prompt-sample
  pairs, five folders, LPIPS) when the GenEval image folders `results/S4/geneval/images` and `results/S4X/x4/images` are present.
* Changes to the sources of the figure scripts relative to the internal versions (all else is path mapping and translated comments):
  `style_v8.py` honours the environment variable `P24_FIG_OUT` as the output directory; `fig_replay.py` reads the compact replay tables;
  `fig_qualitative.py` has the image-cache mode above; `_lpips_cpu.py` and `fig_qualitative.py` take the torch home and Python executable
  from the environment instead of internal paths; the `--check` modes of the figure scripts use the system temporary directory.
* **Matplotlib version.** The shipped figure files were rendered with matplotlib 3.9.2: with that version all eight PDFs and
  `replay_summary.csv` are byte-identical to the shipped ones (maximum pixel difference 0 at 150 dpi). With matplotlib 3.11.2 (the
  version in `env/lock_p24_diff.txt`) the drawn content is the same, but tight bounding boxes shift by one to three pixels and text is antialiased slightly
  differently (visible as pixel differences in the fixed-size framework figure), so the PDFs
  differ in bytes and `--compare` reports the pixel differences with a note. `pip install matplotlib==3.9.2` gives identical files.

## Profiling traces

`results/S5/profiling_traces/` holds kernel-level traces exported from the Nsight Systems captures used in the paper
(19 traces: 512x512 eager/compiled/captured variants, 256x256 and 768x768 capture checks, the SD-Turbo check). Each
`*.kernels.csv` lists every GPU kernel and memcpy inside the three steady-state requests (short kernel name, start, duration,
stream, grid/block, CUDA-graph node); `index.csv` gives the SHA-256 of the source capture. The original `.nsys-rep`/`.sqlite`
files embed host metadata and are not distributed; `code/scripts/export_kernel_traces_S5.py` regenerates the CSVs from them.

## Data

Details in `docs/DATASET.md`. Only DiffusionDB metadata (prompts and image sizes, CC0) is used; no DiffusionDB images are
distributed (nine images generated by our models for GenEval prompts are shipped for the qualitative figure). Prompts in the small traces are third-party text and are included unmodified (some are not in English).

## Models (not distributed)

Model weights are not part of this repository. Revisions are pinned in `index/model_revisions.json`:

* base `stable-diffusion-v1-5/stable-diffusion-v1-5`, revision `451f4fe16113bff5a5d2269ed5ad43b0592e9a14`
* LoRA `latent-consistency/lcm-lora-sdv1-5`, revision `cf2fced511dbe7e26c8d1d397e728fbab875db4b`
* the LoRA is fused into the UNet, saved as fp16; SHA-256 of every file of the fused model are listed in the same file
  (`fused_files_sha256`) so a rebuilt copy can be verified.
* second model of the mechanism check (X10): `stabilityai/sd-turbo`, revision `b261bac6fd2cf515557d5d0707481eafa0485ec2`
  (`index/model_revisions_x10.json`); it is under the Stability AI Community License, so only the revision is given here.

## Repository layout

```
code/p24/        library: simulator, policies, workload generator, runners, paper tooling, reproduce_main_figure
code/scripts/    experiment drivers, analysis, verdict and figure scripts (one per experiment, named by stage)
code/tests/      tests (CPU-only ones are listed in tests/cpu_suite.txt)
docs/            DATASET.md, hardware_software.md, capture_constraints.md, workload_declaration.md, internal_sources.md, extra_results.md, NOVELTY.md (novelty statement)
env/             lock file, direct requirements, constraints
index/           model revisions and fused-weight hashes
results/         raw CSV/JSON of all experiments, frozen cost tables, traces (N <= 1000), verdict files
paper/           LaTeX source and figures of the paper (paper/latex), generated numbers/tables (paper/paper), main.pdf
MANIFEST.sha256  SHA-256 of every file in this export
```

Directory names were translated for the public export (for example `results/` and `code/`); the file contents are the
original files except for translated comments and messages and mapped paths.

## Provenance of hashes

Result files, verdict files and logs record SHA-256 hashes of the *internal* (untranslated) files. For every
exported file, `MANIFEST.sha256` gives the hash of the exported bytes and `docs/export_manifest.csv` gives both the
exported hash and the hash of the internal source file (`src_sha256`), so a hash quoted in a result file can be matched to its exported counterpart. Translated `.py` files differ from
their internal sources only in comments, docstrings and message strings (checked by an AST comparison).
Four files are checked by hash at run time by the frozen simulator guard and are therefore shipped byte-identical, with
their original (partly Chinese) comments: `code/p24/policy/base.py`, `code/p24/policy/ours.py`, `code/p24/sim/prior.py` and
`results/S3/workload/sha256_manifest.txt`; English copies of the three `.py` files are in `docs/frozen_code_en/`. The frozen
`prior.py` reads its statistics file under the internal directory name, so the repository contains one compatibility link
(a top-level directory with the internal, Chinese name of `results/`, holding only a link to
`results/S2/workload/workload_stats.json`).
A few `% src:` comments in the paper sources (`paper/latex/main_v8.tex`, `main_v8_appendix.tex`) point to internal working reports
written in Chinese or to internal report files; those are not part of this repository and are listed in `docs/internal_sources.md`
(with hashes). Every number they support is also
reproducible from the result tables named in the same comments or in `paper/paper/numbers_manifest.csv`.

## Limitations

Declared (not measured) batch and guidance distributions; one sequential serving process without batching or concurrency
(queueing and tail latency only post hoc: `python -m p24.paper.queueing_replay`, `results/S5/queueing/`); one GPU model (RTX 4090) as the main platform (cost model and AOT also checked on an H200);
serving results for one model (mechanism also checked on SD-Turbo); the offline AOT build time is excluded from service
time and its amortization is computed by the cost model; the compile-or-eager oracle bound excludes graph capture; bit-identity under a binding memory cap is not shown; GPU clocks were not locked.
See the Discussion section and the appendix of the paper for the full list.

## Citation

Please cite the paper: Kunlin Yang and Ibrahim (Abe) M. Elfadel, "When Do Compilation and CUDA Graphs Pay Off in Few-Step
Diffusion Serving?" (2026; paper in `paper/main.pdf`; code and data: https://github.com/kleenY/p24-diffusion-compile-graphs).

## License

Code: MIT. Documentation, figures and result tables: CC BY 4.0. See `LICENSE`. Third-party data and models keep
their own licenses (`docs/DATASET.md`).
