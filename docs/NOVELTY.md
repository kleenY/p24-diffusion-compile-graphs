# Novelty Statement

**Project 24 (COSC738).** *When Do Compilation and CUDA Graphs Pay Off in Few-Step Diffusion Serving?*

- Paper: `paper/main.pdf`.
- Code and data: https://github.com/kleenY/p24-diffusion-compile-graphs.

All numbers are those of the paper. Unless stated otherwise, they were measured on one RTX 4090 with Stable Diffusion 1.5 + LCM-LoRA (fp16, four steps). Ratios are total service time relative to eager execution, with every per-process one-time cost charged.

Our literature search was careful but not exhaustive. "Closest prior work" refers to the sources we read; App. A of the paper compares them property by property.

## Contributions and closest prior work

### 1. A cost model that prices every new request shape (Sec. III-A, Table I)

*New.* We treat per-shape compilation and graph capture as investments. Each execution mode has:
- a one-time cost that depends on the cache state;
- a steady-state latency;
- a graph memory.

The break-even count n* = c/Δ is the number of requests after which a mode repays its one-time cost. For compilation with capture at 512² (batch one), it is 304 requests from a warm disk cache and 1826 from empty caches, with the compile and capture costs measured separately (293 and 1806 from the first request in this mode alone); for capture alone it is 43.

Deciding online when to upgrade a shape is a ski-rental problem, and the break-even rule pays at most one additional one-time cost per shape (plus one request's saving). A compile-or-eager oracle that knows every shape's request count bounds what an online compile-or-eager rule could gain. Coordinate descent gives a feasible solution; an integer program that charges each shared compiled component at its cheapest first-compile cost gives an upper bound on the saving.

Every per-process one-time cost is charged to service time. The offline build of ahead-of-time packages is amortized over the processes that share it (Eq. 3).

*Closest prior work.*
- Ski rental (Karlin et al., 1988) and its learning-augmented variants (Purohit et al., 2018).
- Cost-benefit recompilation in adaptive JIT compilers (Arnold et al., 2000).
- Cost-aware caching: GreedyDual-Size (Cao and Irani, 1997).
- GraCE (OSDI 2026) decides per graph whether capture pays, but treats compilation as amortized.
- Ekelund et al. (2025) weigh graph creation against replay benefit in HPC codes.

We apply the decision per request shape in a diffusion service, using a measured cost table and memory accounting.

### 2. Where the speed-up comes from, and what a memory cap costs (Secs. V-A, V-D; App. C, F)

*New.* We give a kernel-level account of one short diffusion request on the RTX 4090.
- **Compilation.** At 512² (batch one), it cuts GPU kernel time by 20.7% and the number of kernels per request from 5134 to 3180. The large operators (convolution, GEMM, attention) change by only 0.4%.
- **Layout conversions.** Removing cuDNN layout conversions alone accounts for 81% of the net reduction.
- **Capture.** It removes host launch gaps, not kernels. It saves 4.4–5.7 ms per request, 1.2–1.4 times the derived GPU idle time of 3.4–4.5 ms. As a share of a request, this saving falls from 11.65% at 256² (batch one) to 0.55% at 768² (batch four, CFG). On an H200, capture alone is 1.41× faster than eager at 512² (not traced), so the small capture gain is specific to the 4090.
- **Second model.** Both mechanisms recur on SD-Turbo.

**Memory cap.** A binding 16 GiB allocator cap broke output bit-identity in one of four configurations. A 2306 MiB cuDNN workspace no longer fit, so cuDNN silently switched convolution algorithm. With expandable segments, whole-process peaks fell to 13.1–13.3 GiB and outputs were bit-identical in four of four configurations, but the cap was then not reached.

*Closest prior work.*
- PyTorch and Hugging Face guidance recommends compilation and CUDA Graphs as standard practice.
- Nimble replays an ahead-of-time schedule as a graph.

Neither quantifies, for a diffusion request, which kernels compilation removes or how capture's saving compares with the derived GPU idle time.

PyTorch documents a per-process memory fraction, which limits only its caching allocator, and expandable segments. We found no report of a whole-process memory bound over many shapes combined with an output-identity check.

### 3. A negative result for online caching in long-lived processes with warm caches, explained by two bounds (Sec. V-B; App. D)

*New.* The setting is 10^4 requests per process from a warm disk cache. Our online cache is reuse-aware, memory-budgeted and falls back to eager execution.
- **Simulator.** The cache is 4.4% slower than compiling every shape on first use (95% CI [4.3, 4.5]%, slower on all ten held-out seeds).
- **Real replay.** A fresh stream keeps the order: the cache takes 0.942× and compiling on first use 0.902× the eager service time.

Two bounds explain the result. From a warm disk cache, compiling on first use spends only 7.34% of its time on one-time costs at 10^4 requests. Even with known request counts, compile-or-eager choices save 0.83% (coordinate descent) and at most 0.90% (integer-program bound; at most 1.02% on any seed), well below the 2% target.

Other designs do not help, for measured reasons:
- posterior-based admission takes 1.047× the time of compiling on first use;
- background compilation slows concurrent eager requests 9.6-fold;
- Inductor kernel tuning takes 1.088× that time at 300 requests.

From empty caches at 10^3 requests, the cache avoids the 4.44× loss of compiling on first use and ties eager (0.997). This is an avoided loss, not a speed-up. In a post-hoc queueing replay with Poisson arrivals at half of eager's capacity, compiling on first use from empty caches builds a backlog that never clears within the stream (99th-percentile latency 638 s against 1.26 s for eager and the cache); from a warm disk cache, the cache's 99th percentile is 4.9 s (eager 1.32 s, compiling on first use 69 s).

*Closest prior work.*
- vLLM and SGLang capture graphs for configured batch sizes.
- PyTorch can run unseen shapes eagerly or compile with dynamic shapes.
- stable-fast and OneDiff compile diffusion pipelines and report steady-state speed-ups for fixed shapes; their READMEs mention dynamic shapes, but we found no per-shape cost accounting.
- Diffusion serving systems choose model variants (DiffServe) or batch mixed resolutions (MixFusion, PPoPP 2026).

None of these charges per-shape compilation to service time or bounds what online rules could gain.

### 4. Ahead-of-time packages for a bounded shape set, and when each strategy pays off (Sec. V-C, Fig. 2; App. E)

*New.* With packages prebuilt on disk, AOTInductor packages take 0.890× the eager service time on fresh real streams at 10^3 requests per process (95% CI [0.8895, 0.8907]), and 0.845× at 10^4.

The offline build (about 35 min) is excluded from these ratios. By Eq. (3), it pays only when shared: by about 87 processes at 10^3 requests, or 6.3 at 10^4.

A bounded set of 15 of 32 shapes, chosen by the break-even model, needs 985 instead of 2096 s of build time. On fresh 10^3-request W2 and W5 streams, it takes 0.994× and 1.002× the full set's time.

On an H200, AOT takes 0.760× the eager time at 10^3. A regime map shows which strategy pays off as a function of requests per process and cache state.

*Closest prior work.*
- AOTInductor is a PyTorch feature; we claim nothing for ahead-of-time compilation itself.
- Medusa (ASPLOS 2025) and Foundry (arXiv 2026) materialize CUDA Graph state offline to shorten LLM cold starts. They work over configured batch sizes rather than request shapes, without break-even selection or a build budget.
- vLLM, SGLang and TensorRT use fixed bucket or profile lists.

## Position

Within our search, no prior work does all three of the following for a mixed-shape diffusion workload under a memory budget:
- charges every per-shape compilation and capture cost to service time;
- bounds, with a compile-or-eager oracle, what an online rule could gain;
- validates the analysis on real request replays.

## What we do not claim

- **Online cache.** It is not faster than compiling on first use in long-lived processes with warm caches; the primary hypothesis was not supported.
- **Empty caches.** There the cache only ties eager (0.997). It avoids a loss and is not a speed-up.
- **Oracle.** Its bound (at most 1.02%) covers compile-or-eager choices only; it excludes graph capture and the memory budget.
- **AOT gain.** It requires packages on disk before serving and about 10^3 or more requests per process; at 300 requests AOT only matches eager (0.985). The build is excluded from the ratios and pays only when shared across processes.
- **Bounded set.** It saves build time at 10^3 requests; it is not faster than the full set.
- **Memory cap.** Bit-identity under a binding memory cap is not established; the bit-identical runs did not reach the cap.
- **Workload.** Prompts and resolutions come from DiffusionDB; batch sizes and the CFG share are declared, not measured.
- **Simulator.** Results beyond the replayed streams rest on a simulator checked against real replays. The initial simulator over-predicted every validation cell, by up to 12.5%; the revised simulator predicts new replays within 2.26%.
- **Models and platforms.** Serving results come from one main model per platform. The mechanism was checked on SD-Turbo, and the cost model and AOT route on an H200. H200 numbers are never pooled with RTX 4090 numbers.

## Verification status of the comparisons

- **Published versions.** GraCE (OSDI 2026; preprint "PyGraph") and MixFusion (PPoPP 2026; preprint "PatchedServe") are cited in their published versions. That MixFusion and PatchedServe are the same work is our inference: they share authors, design and reported gains, but the authors do not state it.
- **Foundry** is an arXiv preprint (2026); we found no peer-reviewed version.
- **Tools.** Statements about vLLM, SGLang, TensorRT, stable-fast, OneDiff and PyTorch features rest on their documentation. We did not check their code for the absence of a runtime shape policy or eviction.

## Evidence in the repository

- **Cost table and break-even counts:**
  - `results/S2/cost_table/merged/cost_table.csv`
  - `results/S2/breakeven/breakeven.csv`
- **Kernel accounting:**
  - `results/S4X/ceiling/kernel_breakdown.csv`
  - `results/S4X/ceiling/ceiling_accounting.csv`
  - Nsight kernel traces (CSV): `results/S5/profiling_traces/`
- **Online cache:** `results/S3/sim_eval/h4_verdict.json`
- **Oracle bound:** `results/S5/oracle_bound/` (script `code/scripts/oracle_upper_bound_S5.py`)
- **Queueing replay:** `results/S5/queueing/` (`python -m p24.paper.queueing_replay`)
- **H200 runs:** `results/S4/h200/`, `results/S4X/X7/`
- **Real replays:**
  - `results/S4X/x5/verdict/`
  - `results/S4X/x9/verdict/`
  - `results/S4X/x8/verdict/`
- **Ahead-of-time route:**
  - `results/S4P/p5d/verdict/d123_verdict.json`
  - `results/S4X/x3/verdict/`
- **Second model:** `results/S4X/x10/verdict/verdict_X10.json`
- **Figures:** `python -m p24.paper.figs_v8.build_figs_v8` (run from `code/`) redraws every figure of the paper from these files on a CPU.
- **Tables:** they are regenerated by the scripts listed in `README.md`.
