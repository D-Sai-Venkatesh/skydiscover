# llm-d LAS fairness — evolve `Pick` with a discrete-event simulator

Evolve the **scheduling logic of the real llm-d-router LAS fairness plugin**
(`pkg/epp/framework/plugins/flowcontrol/fairness/program-aware`) with
skydiscover, scoring each candidate on a fast, deterministic discrete-event
simulator (DES) instead of slow real benchmarks.

The candidate program is the plugin's `strategy_las.go`. Evolution mutates a
**single `// EVOLVE-BLOCK`** (skydiscover's standard marker; adaevolve uses one
block) — the `Pick` scoring body. It is **not** limited to reweighting service vs.
head-wait: inside that one block the evolved code may define **local helper
closures**, derive **any new feature** from the raw queues/metrics, and persist
**new state** across calls via the fixed `LASStrategy.evolveState` scratch map.
Everything else — the signatures, the `OnCompleted` cost math (the
`OnCompleted(100,50)⇒200` oracle), the clock seam, and the deterministic arg-max —
is fixed: the evaluator re-splices only the EVOLVE-BLOCK into a pristine seed, so
out-of-block edits are discarded. The simulator compiles that **exact code** into
the real plugin and drives its real lifecycle hooks (`Pick` → `PreRequest` →
`ResponseBody`) over a multi-tenant workload.

## ▶ Run the evaluator (score a candidate)

```bash
# from this directory.
# 1. ONE-TIME: build the pinned llm-d-router clone the evaluator overlays onto.
#    Self-contained: clones upstream + applies clock-seam.patch + simclock.go.
#    Never pushes to llm-d-router. Needs `git` + `go` on PATH (any OS/arch).
bash setup_clone.sh
# 2. score the seed (or any candidate .go) -> combined_score (higher is better),
#    aggregated over several seeds. `go` is taken from PATH; if it isn't there,
#    set GO_BIN, e.g.  GO_BIN=$(which go) python evaluator.py strategy_las.go
python evaluator.py strategy_las.go
```

Returns `{combined_score, validity, seed*_p99_wait_ms, seed*_jain_wait, ...}`.
Missing `EVOLVE-BLOCK` markers / compile errors / runtime failures fail **safe** to
`combined_score: 0.0` with an `error`. By default the evaluator scores over the
**full corpus — all 1,781 programs** (`traces/sessions_full.json`, committed) at a
program arrival rate of 15/s, single replica, on the Qwen3-30B-A3B/4×H100 profile.
The full evolution run is in [§3 below](#3-run-the-evolution).

---

## Status at a glance

This is built milestone-first. **What works today is M0–M3b + M2c**: the loop,
paged KV cache + continuous-batching engine, a **FLOPs/bandwidth roofline** with
real model profiles (Qwen3-30B-A3B, Llama-3.1-70B, Llama-3.1-8B on H100), and
real-trace replay as a per-session **causal DAG**. The Docker
`ContainerizedEvaluator` for scaled evolution (M4) is the remaining milestone.

| Part | Status | Notes |
|---|---|---|
| Clock seam (sim-time injection into the plugin) | ✅ done | `simclock.go` + 7 call sites; package tests still pass |
| Build the real seamed plugin natively (no CGO) | ✅ done | `go test` green on `golang:1.25.11` |
| Sim driver drives real `Pick`/`PreRequest`/`ResponseBody` | ✅ done | `sim/main.go` via the factory + repo mocks |
| Determinism (same seed → identical metrics) | ✅ done | verified |
| Leverage (LAS vs FCFS vs SJF move the metrics) | ✅ done | M1 probe |
| Evaluator contract (re-splice + `-overlay` build + score) | ✅ done | `evaluator.py`; broken candidates fail safe to score 0 |
| Objective: p99 queue-wait + Jain wait-fairness (smooth) | ✅ done | `objective.yaml` |
| **Engine: KV cache + continuous batching** | ✅ **M2b done** | `sim/main.go`: batched engine, KV-gated admission, closed-loop multi-turn sessions |
| **KV cache (paged, LRU, prefix reuse)** | ✅ **wired in + unit-tested** | `sim/kvcache.go`; gates admission + prefix hits cut prefill; `go test -run KVCache` green |
| **Roofline timing (FLOPs/bandwidth, profiles)** | ✅ **M2c done** | `sim/roofline.go`: step = max(compute, memory), TP/FP8/MoE/MFU-aware (ported from BLIS `sim/latency`); profiles Qwen3-30B-A3B & Llama-3.1-70B (4×H100) + Llama-3.1-8B (H100); `--profile` flag. Uncalibrated → relative rankings |
| **Real trace replay (`Exgentic/agent-llm-traces`)** | ✅ **M3b done** | `make_trace.py` → per-session **causal DAG** (output→input/tool edges, transitive reduction, temporal fallback, `shared`/`output`/`unique` input segments); `sim --trace` replays the DAG with segment-driven KV reuse + parallel-branch concurrency |
| Containerized eval (Docker, parallel scale) | ❌ **M-later** | `golang:1.25.11` image + `ContainerizedEvaluator` |

> **KV cache (M2b, done):** the paged KV cache (`sim/kvcache.go` — blocks, LRU
> eviction, hierarchical prefix-hash reuse, modeled on BLIS/vLLM) is **wired into
> the engine**: admission is gated by free blocks (back-pressure → admission
> stalls under pressure) and prefix-cache hits reduce prefill work. The engine
> does continuous batching (`--max-batch`) over a closed-loop multi-turn workload
> (`--concurrent` sessions whose turns share a growing token prefix, so reuse
> fires).
>
> **Roofline timing (M2c, done):** service time comes from a **FLOPs/bandwidth
> roofline** (`sim/roofline.go`, ported from BLIS `sim/latency`): each request is
> one prefill step over its uncached tokens plus one decode step per output token,
> where step time = `max(compute_time, memory_time)` — TP-, FP8-, MoE- and
> MFU-aware. A request's prefill is compute-bound (large GEMMs), decode is
> memory-bound (weights re-read from HBM each step, amortized over the batch). Pick
> a model with `--profile` (`qwen3-30b-a3b-4xh100`, `llama-3.1-70b-4xh100`,
> `llama-3.1-8b-h100`). **Uncalibrated** (published H100 coefficients) → latencies
> are *relative rankings*, not physical. e2e p99 on the real trace: Qwen3-MoE
> ≈ 0.45 s, Llama-8B ≈ 1.15 s, Llama-70B ≈ 2.7 s (4×H100) — the right MoE-vs-dense
> ordering. **Leverage finding:** Qwen3-MoE is too fast to queue on the small
> 137-session harness, but over the **full 1,781-program corpus** at an open-loop
> arrival rate of 15/s on a single replica it is firmly over-subscribed, so it is
> the default evolution regime (baseline LAS p99-wait ≈ 488 s / Jain ≈ 0.65; the
> fair FCFS-like optimum reaches ≈ 209 s / 0.95). Heavier profiles
> (`llama-3.1-70b-4xh100`) remain available via `--profile` / `objective.yaml`.

---

## Layout

```
benchmarks/serving/llm_d_las/
├── README.md            # this file
├── strategy_las.go      # SEED candidate = real plugin Pick + clock seam + EVOLVE-BLOCK
├── evaluator.py         # skydiscover evaluator: re-splice → overlay-build → run sim → score
├── objective.yaml       # combined_score definition (read by evaluator.py, not skydiscover)
├── config.yaml          # skydiscover run config (LLM, prompt, evaluator)
├── clock-seam.patch     # the wall-clock→nowFunc diff applied to the pinned clone
├── simclock.go          # the seam's new file, copied into the clone by setup_clone.sh
├── setup_clone.sh       # one-time: build the pinned llm-d-router clone (self-contained)
├── make_trace.py        # HF parquet → per-session causal-DAG sessions.json (M3b)
├── traces/              # raw parquet shards + preprocessed sessions{,_harness}.json
└── sim/                 # the discrete-event simulator (Go module)
    ├── go.mod           # replace github.com/llm-d/llm-d-router => <pinned clone>
    ├── main.go          # DES driver: DAG workload, event loop, cadence, metrics
    ├── kvcache.go       # paged KV cache (blocks, LRU, prefix-hash reuse)
    ├── kvcache_test.go  # KV unit test (M2b)
    ├── roofline.go      # FLOPs/bandwidth roofline + model/hardware profiles (M2c)
    ├── roofline_test.go # roofline physics tests (M2c)
    └── dag_test.go      # DAG-engine tests: branch overlap, serialization, segment id-reuse (M3b)
```

Build dependency (one level above the skydiscover repo): the pinned
`../llm-d-router @48b7dffe` clone — set up by `bash setup_clone.sh`. (`inference-sim`
@d059008f and `inference-perf` @f6a819e9 were the *porting sources* for the
roofline / DAG builder; they are NOT needed to build or run the eval.)

---

## How it works

1. **Clock seam** — the real plugin reads `time.Now()`/`time.Since()` in `Pick`,
   decay, metrics and eviction. In a DES, sim-time ≠ wall-clock, so those reads
   are routed through a package-level `nowFunc` (`simclock.go`,
   `programaware.SetNowFunc`). This is the only change to upstream logic
   ("exact logic with an injected clock"); the diff is `clock-seam.patch`.
2. **Driver** (`sim/main.go`) constructs the real plugin via
   `ProgramAwarePluginFactory(..., nil)` and drives the public interfaces
   (`FairnessPolicy.Pick`, `PreRequest`, `ResponseBodyProcessor.ResponseBody`)
   using the repo's `flowcontrol/mocks`. A discrete-event loop replays a
   multi-tenant arrival stream into a single-server engine; the saturation gate
   (`running >= capacity`) mirrors the real controller's stop-when-saturated
   dispatch, one request per cycle.
3. **Evaluator** (`evaluator.py`) re-splices ONLY the candidate's `EVOLVE-BLOCK`
   into the pristine seed (so signatures / `OnCompleted` / the seam can't be broken
   — the `OnCompleted(100,50)=>200` oracle holds by construction), then builds the
   driver with `go run -overlay=...` mapping the candidate over the clone's
   `strategy_las.go`. The shared clone is never mutated → concurrent evaluations are
   race-free. It runs several seeds and aggregates into one `combined_score`.

Only the three hooks + `LASStrategy` are real code; the dispatch cadence,
saturation detector and engine are faithful **models**.

> **`EVOLVE-BLOCK` is skydiscover's standard marker; we use exactly one.** The
> region is the literal comment pair `// EVOLVE-BLOCK-START/END` in `strategy_las.go`
> (what adaevolve edits) plus the matching `MARK_START/END` in `evaluator.py` (the
> re-splice boundary). To give evolution "new state / helpers" without a second
> block, the `LASStrategy.evolveState` scratch map is a *fixed* field the one block
> may use, and helpers are written as local closures inside the block.

> **Dumps and plots are offline analysis, not part of the evolution loop.** During a
> skydiscover run the evaluator only needs the `combined_score` — it never produces
> dumps or plots. The `--dump-programs` / `--dump-waits` flags and the `analysis/`
> CDF scripts are a *separate* step you run by hand on a chosen program (the baseline,
> or a winning evolved candidate) to visualize its behavior. Evolve first, pick a
> winner, *then* run it with `--dump-*` and plot.

---

## Prerequisites

- **Go 1.25.x** on `PATH` (matches `llm-d-router` `go.mod`; built natively, no
  CGO; any OS/arch — macOS arm64/amd64, Linux, Windows).
- **The pinned `llm-d-router` clone** — the ONLY external dependency and the one
  thing not already in this repo. Run **`bash setup_clone.sh`** once: it clones
  upstream read-only, pins `48b7dffe`, applies `clock-seam.patch`, and drops in
  `simclock.go`. Self-contained (patch + `simclock.go` are committed here) and
  never pushes to `llm-d-router`.
- **Python 3.12 + PyYAML** for `evaluator.py` (`pip install pyyaml`).
- For the full skydiscover loop: the skydiscover Python env + an LLM endpoint.

Set `GO_BIN` to your go binary only if `go` isn't on `PATH` (e.g.
`GO_BIN=$(which go)` on macOS/Linux).

---

## Usage

### 0. Build the trace (once)
```bash
# HF parquet shards in traces/raw/ → per-session causal-DAG sessions.json.
python make_trace.py --program-key harness --out traces/sessions_harness.json
# --program-key {session_id|harness|benchmark};  session_id = no Pick leverage,
# harness (3 programs) = leverage. objective.yaml points at sessions_harness.json.
```

### 1. Run the simulator directly
```bash
cd sim
TR=../traces/sessions_harness.json
go run . --picker=las  --trace=$TR --seed=1   # the real plugin over the real DAG
go run . --picker=fcfs --trace=$TR --seed=1   # baseline: first-come-first-served
go run . --picker=sjf  --trace=$TR --seed=1   # baseline: shortest-job-first
go run . --picker=las  --seed=1               # synthetic closed-loop workload (no trace)
# flags: --picker --seed --trace --profile --max-batch --concurrent --kv-blocks
#        --block-size --sessions-per-tenant --turns (synthetic only) --out=<file>
# --profile: qwen3-30b-a3b-4xh100 | llama-3.1-70b-4xh100 | llama-3.1-8b-h100
```
Prints metrics JSON: `queue_wait_ms_{mean,p50,p99}`, `jain_wait`, `kv_hit_rate`,
`admission_stalls`, `throughput_rps`, `by_tenant_avg_wait_ms`.

### 2. Score one candidate (the skydiscover contract)
```bash
GO_BIN=/path/to/go python evaluator.py strategy_las.go    # baseline seed
GO_BIN=/path/to/go python evaluator.py /tmp/candidate.go  # any candidate
```
Returns `{combined_score, validity, seed*_p99_wait_ms, seed*_jain_wait, ...}`.
Missing markers / compile errors / runtime failures → `combined_score: 0.0` with
an `error`.

### 3. Run the evolution
```bash
cd <skydiscover repo root>
export LITELLM_API_BASE=... LITELLM_API_KEY=...
skydiscover-run benchmarks/serving/llm_d_las/strategy_las.go \
                benchmarks/serving/llm_d_las/evaluator.py \
                -c benchmarks/serving/llm_d_las/config.yaml -s adaevolve
```

### 4. Sanity checks
```bash
# Determinism: two same-seed runs are identical
cd sim && go run . --picker=las --seed=1 >a && go run . --picker=las --seed=1 >b && diff a b && echo OK
# Oracle + plugin invariants: the real package tests (incl. OnCompleted=>200)
cd ../../../../llm-d-router && go test ./pkg/epp/framework/plugins/flowcontrol/fairness/program-aware/...
```

### 5. Per-program CDF plots (over ALL programs, by default)
```bash
# One command: run the DES over ALL 1,781 programs (traces/sessions_full.json,
# committed) and plot the per-program CDF of total client-side time -- overall and
# grouped by quartile of #requests. Needs matplotlib.
cd analysis && ./run_cdf.sh                      # default profile qwen3-30b-a3b-4xh100
cd analysis && ./run_cdf.sh llama-3.1-70b-4xh100 # any profile
# env: GO_BIN (default "go"), PYTHON (default "python")
```
This writes `analysis/<profile>_cdf.png` (e.g. `qwen3-30b-a3b-4xh100_cdf.png`).
`run_cdf.sh` uses `--light-kv`: the full contexts (median ~26k, max ~178k tokens)
make per-token KV id materialization+hashing infeasible (~10 GB), so `--light-kv`
derives the KV-reused prefix from the trace segments instead (no id streams, ample
KV assumed). It reproduces full-mode timing exactly where contexts are small enough
that full mode never evicts. Example (Qwen3-30B-A3B / 4xH100): median total client
time **113 s**, p90 422 s, p99 899 s; quartile-by-#requests medians 48 / 92 / 148 /
369 s for 2–7 / 7–13 / 13–27 / 27–151 requests.

The plotter is also usable directly for other views:
```bash
python plot_programs_cdf.py --in <dump>.json --out x.png \
  --field e2e_ms   # serving-only latency (queue+prefill+decode) instead of total
  --group fixed     # fixed request-count buckets instead of quartiles
```

**Data:** `traces/sessions_full.json` (all 1,781 programs, 8.3 MB) is committed, so
the full-corpus run needs no download. To regenerate it (or after changing
`make_trace.py`), run `analysis/download_full_dataset.sh` (fetches the 39 raw
HuggingFace shards, ~940 MB, gitignored, then rebuilds the trace).

---

## Configuration

- **`objective.yaml`** (read by `evaluator.py`): `latency_scale_ms`,
  `jain_floor`, `w_latency`, `w_fairness`, `seeds`, and `sim` knobs
  (`n`, `capacity`, `mean_inter_us`).
  `combined_score = (scale/(scale+p99wait))^w_latency · smoothstep(jain; floor,1)^w_fairness`.
  Smooth (no hard gates) so the optimizer always has a gradient.
- **`config.yaml`** (skydiscover): LLM pool, prompt, `evaluator.evaluation_file`,
  timeouts. Objective lives in `objective.yaml` because skydiscover drops unknown
  top-level config keys.
- **`sim/main.go` flags**: workload size/shape and engine concurrency.

---

## What the metrics mean

- **queue_wait** = time a request waits between enqueue and dispatch. This is
  the quantity `Pick` controls; it is the optimization target.
- **jain_wait** = Jain's fairness index over per-tenant *average* wait — the
  exact metric the real plugin computes (`computeFairnessIndex`). 1.0 = perfectly
  fair, → 0 = one tenant starved.
- **throughput** is engine-bound (not a `Pick` lever) — reported for context.

Example (default regime — Qwen3-30B-A3B/4×H100, full corpus, open-loop rate 15/s,
single replica): the seed LAS scores `combined ≈ 0.19` (p99 wait ≈ 488 s, Jain
≈ 0.65 — it weights attained-service heavily, so some programs' tail suffers); a
head-wait-driven, FCFS-like Pick scores `combined ≈ 0.69` (p99 wait ≈ 209 s, Jain
≈ 0.95). Evolution climbs this gap. The scheduler↔KV-locality coupling still holds:
`Pick` affects the KV hit rate, a real latency↔fairness↔cache tradeoff to explore.

---

## Roadmap

- **M0 — prove the loop** ✅ : clock seam + drive the real plugin + toy engine +
  deterministic metrics, wired to the evaluator.
- **M1 — objective + leverage** ✅ : queue-wait + Jain; LAS vs FCFS vs SJF probe.
- **M2b — engine** ✅ : paged KV cache (LRU + prefix reuse) wired into a
  continuous-batching engine over a closed-loop multi-turn workload. KV-gated
  admission + scheduler↔cache-locality coupling.
- **M2c — full roofline** ✅ : `sim/roofline.go` ports BLIS `sim/latency`
  (FLOPs/bandwidth, step = max(compute, memory), TP/FP8/MoE/MFU-aware) with a
  HeadDim generalization for decoupled-head models (Qwen3). Profiles
  Qwen3-30B-A3B & Llama-3.1-70B on 4×H100 + Llama-3.1-8B on H100 (`--profile`).
  Tests (`sim/roofline_test.go`) pin the physics: memory-bound decode,
  compute-scaling prefill, KV-reuse savings, MoE < dense. Uncalibrated →
  relative rankings. **Finding:** Qwen3-MoE/4×H100 is too fast to queue here →
  evolution uses Llama-3.1-70B/4×H100 at `concurrent=96/max-batch=4` (see the
  roofline note above). *(GPU+CPU KV tiering: deferred, optional.)*
- **M3a — real workload** ✅ : `make_trace.py` turned the HF parquet into a
  sequential per-session turn list with real token counts + inter-turn think
  time. **Finding:** with `program=session_id` (137 short flows) `Pick` has ~no
  leverage (LAS ≈ FCFS); with `program=harness` (3 tenants) leverage returns.
- **M3b — full causal DAG** ✅ : `make_trace.py` now builds a per-session
  **causal dependency DAG** — a scoped port of inference-perf's
  `otel_trace_to_replay_graph`: causal edges (predecessor output text injected
  into a successor's prompt, or matching tool-call ids), **transitive reduction**
  (collapses the accumulating chat history to direct edges), **temporal fallback**
  (closest non-overlapping earlier call), and message-level **input segments**
  (`shared` = identical leading prefix → KV hit; `output` = injected predecessor
  output; `unique` = new content). `sim/main.go` replays the DAG: an event arrives
  when **all** its predecessors complete + `wait_us`, so independent branches
  overlap and chains serialize; the engine materializes each event's token-id
  stream from its segments (shared → source input-prefix ids, output → source
  generated-output ids, unique → fresh) so KV prefix reuse reflects the real
  conversation. Verified by `sim/dag_test.go` (diamond overlap, chain
  serialization, segment id-reuse) + the M2b KV test. **Data note:** the 3
  available shards are empirically **linear** accumulating conversations (834
  events, 697 causal edges, 0 temporal, 0 branches), so the parallel-branch /
  tool-fan-out machinery is exercised on `dag_test.go` fixtures rather than on
  these shards — it is faithful, general capability for branchier traces (the
  full 1,781-row dataset / future traces). **Use `--program-key harness` for
  evolution** (objective.yaml points at `traces/sessions_harness.json`): LAS p99
  ≈ 1.39 s / Jain 0.72 vs FCFS 1.55 s / 0.82 vs SJF 1.43 s / 0.85 — a real
  latency↔fairness↔KV-locality tradeoff for `Pick` to explore.
- **Determinism note:** `Pick` was restructured so the EVOLVE-BLOCK only computes
  a per-program score and a fixed sorted arg-max selects the winner — otherwise
  Go map order makes equal-score ties (common at t=0) nondeterministic.
- **M4 — scale** : `golang:1.25.11` Docker image + skydiscover
  `ContainerizedEvaluator` for parallel evaluation on the Mac; full evolution
  runs and winner validation.

---

## Caveats

- **Uncalibrated / toy engine today** → results are *relative rankings* of
  candidates, not absolute latencies. Real physics arrives in M2.
- Only the 3 hooks + `LASStrategy` are real code; cadence / saturation detector /
  engine are models.
- Trace tokens (M3) come from foreign tokenizers replayed on the profile model;
  bias largely cancels in relative ranking.
- All four repos are Apache-2.0; copied/ported files retain their headers and a
  NOTICE credits llm-d-router and inference-sim.
