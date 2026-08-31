# Profiling, Benchmarking, and Autotuning

Use this reference when comparing a Gluon kernel with a baseline or improving an existing kernel. Apply [Correctness checks](correctness-checks.md) before measuring the baseline and to every retained candidate or autotuning winner.

The workflow is deliberately top-down:

1. Use Proton to establish whether the kernel is slow and whether a change improved end-to-end performance.
2. Inspect generated GPU code for obvious structural problems.
3. Use a small Nsight Compute pass to determine whether the kernel exposes enough parallelism.
4. Collect only the detailed NCU section needed to test the remaining hypothesis: spills, stalls, instruction mix, or memory behavior.
5. Autotune only bottleneck-relevant, valid configurations.

Proton decides whether performance improved. NCU explains why. Never replace an unprofiled benchmark result with NCU's replayed duration.

## 1. Establish the measurement contract

Before changing the kernel, record:

- GPU model, architecture, SM count, clocks/power state, and relevant software versions;
- shape, dtype, strides, alignment, input distribution, and cache policy;
- grid, tile sizes, `num_warps`, `num_ctas`, stages, buffers, layouts, and specialized instructions;
- latency statistic, warmup/repetition policy, and variability;
- effective bytes or FLOPs used to derive throughput;
- whether allocation, descriptor construction, graph capture, split-K reduction, or fused epilogues are inside the timed boundary.

Use `nvidia-smi` or `rocm-smi` to identify the target and operating state. Obtain peak bandwidth and dtype-specific compute throughput from the target's vendor specifications; management tools do not necessarily report all theoretical limits.

Compile before timing. Allocate stable inputs and outputs once. Reset outputs between trials for atomics, accumulation, aliasing, or persistent state. Compare baseline and candidate with identical synchronization and cold- or warm-cache behavior.

### Keep comparator identities separate

Record each comparator as a tuple of implementation, source, target, timed boundary, workload aggregation, and statistic. An evaluator-reported reference, a supplied baseline table, a locally timed framework implementation, a published optimized result, and a modeled hardware target are different evidence even when each is labeled "baseline" or "SOL."

- Compute a speedup only when numerator and denominator use compatible targets, inputs, timing boundaries, cache policies, and aggregation.
- Otherwise present the values side by side and explain the mismatch; do not silently normalize them.
- Report per-workload latency alongside an aggregate. Use a weighted arithmetic mean for the expected latency of a known workload distribution, or an unweighted arithmetic mean only when shapes are intentionally equiprobable. A geometric mean summarizes multiplicative ratios but is not expected latency.
- Distinguish the arithmetic mean of per-workload latencies, the mean of per-workload speedups, and the speedup of two means; they answer different questions.

## 2. Start with Proton

Proton is the first profiling layer because it can attribute GPU time to named scopes and kernels while carrying the work metadata needed for derived rates.

### Metrics to obtain first

Collect only metrics needed to rank kernels and candidate changes:

| Question | Proton metric or metadata | Interpretation |
| --- | --- | --- |
| Where is GPU time spent? | `time/ms`, `avg_time/ms`, `time/%` | Kernel/scope latency and contribution to the profiled region |
| Is compute work improving? | `flops8`, `flops16`, `flops32`, or `flops64` plus `tflop*/s` | Effective arithmetic rate for the stated work formula |
| Is data movement improving? | `bytes` plus `gbyte/s` or `tbyte/s` | Effective traffic rate for the stated byte formula |
| Is host work material? | `cpu_time` from `cpu_timed_scope` | Host preprocessing or launch-side overhead |
| Did launch/configuration change? | Triton launch metadata and custom `(pty)` metrics | Tile, grid, stages, CTA count, or other configuration properties |

Effective work is algorithmic work, not automatically hardware traffic. State the formula. For example, dense GEMM commonly uses `2 * M * N * K` FLOPs, while a copy counts one read and one write. Correct the formula for causal masking, sparsity, routing, quantization, fusion, padding, and reduction kernels.

### Profile the exact dispatch and rank hot work

For a shape-dispatched or multi-kernel entry point, profile the final dispatch rather than a convenient surrogate kernel. Cover the representative workload suite with the production stream and dependency structure, then aggregate:

- API or scope time by workload shape or workload class;
- summed kernel time by component, such as row construction, matrix compute, reduction, or output;
- each workload's contribution to total time; and
- launch count and configuration for every selected path.

Use the resulting Pareto ranking to choose the next kernel and shape. A component that dominates one large shape may be irrelevant to the overall distribution, while small shapes may be dominated by launch or host latency. Recompute the ranking after a retained change because the bottleneck can move.

### Minimal Proton pattern

```python
import triton.profiler as proton


M, N, K = shape
scope_metrics = {
    "bytes": bytes_moved,
    "flops16": 2.0 * M * N * K,
    "BLOCK_M (pty)": BLOCK_M,
    "BLOCK_N (pty)": BLOCK_N,
}

session = proton.start("gluon_before", context="shadow", hook="triton")
with proton.scope(f"kernel [M={M}, N={N}, K={K}]", scope_metrics):
    run_kernel()
proton.finalize(session)
```

View the outcome metrics without collecting hardware counters:

```bash
proton-viewer -m time/ms,tflop16/s gluon_before.hatchet
proton-viewer -m time/ms,gbyte/s gluon_before.hatchet
```

Use `proton-viewer --list` when metric availability is unclear. Filter to the target kernel or scope and save separate before/after profiles. Use the same work metadata in both profiles.

### Proton decision point

- If latency is noisy, fix the benchmark before profiling deeper.
- If effective GB/s is already near the relevant machine bound, prioritize traffic reduction, fusion, or locality rather than more occupancy.
- If TFLOP/s is low, the cause is still unknown: parallelism, dependency latency, instruction mix, spills, memory feeding, or synchronization can all limit compute rate.
- If a candidate is not faster in a clean Proton comparison, do not use NCU to redefine it as an improvement. NCU may still explain the regression.

Proton PC sampling and intra-kernel instrumentation are optional intermediate tools when source attribution or partition timing is needed. They add overhead and are not required for the initial rate comparison.

### Separate device, enqueue, and synchronized wall time

For multi-kernel, multi-stream, or launch-heavy APIs, measure these boundaries independently:

- **Steady device time:** GPU-event time for the intended stream/dependency graph after warmup.
- **CPU enqueue time:** host time to issue the work without forcing completion.
- **Isolated wall time:** entry-to-device-synchronize time for one invocation.

CPU enqueue can overlap GPU execution, so do not add enqueue time to device time. Compare wall and device measurements to estimate unhidden host or launch contribution, using independent repetitions for each boundary. Use device time to diagnose kernels and isolated wall time to judge user-visible API latency. If small workloads are wall-bound while large workloads are kernel-bound, optimize them as different workload classes.

## 3. Inspect generated code before NCU

Inspect the available TTGIR, LLVM IR, PTX/SASS, or AMD target code for obvious structural problems:

- unexpected `gl.convert_layout` lowering, shuffles, or shared-memory round trips;
- scalarized or uncoalesced global operations;
- missing expected MMA, TMA, tensor-memory, vector, or async-copy instructions;
- local-memory loads/stores or compiler spill diagnostics;
- redundant loads, stores, address arithmetic, barriers, waits, or control flow;
- register, shared-memory, and code-size growth between versions.

Generated code forms a hypothesis. It does not establish the runtime bottleneck or prove a speedup.

## 4. Use NCU as a targeted escalation

Nsight Compute applies to NVIDIA kernels. Section and metric availability varies by GPU and NCU version, so inspect the local installation first:

```bash
ncu --list-sets
ncu --list-sections
ncu --query-metrics
```

Do not begin with `--set full`. Hardware counters may require multiple kernel replays; source-level SASS metrics can require software patching. Broad collection increases runtime, perturbs cache/state, and makes before/after comparison harder.

Isolate one kernel and one representative launch with `--kernel-name`, `--launch-skip`, and `--launch-count`. Save reports for baseline and candidate. Use the smallest section set that answers the current question.

Prefer sections because they carry compatible metrics and rules. When a single raw metric is enough, query its exact suffix on the local GPU before collecting it. Representative names include:

| Question | Representative NCU metric |
| --- | --- |
| Overall SM utilization | `sm__throughput.avg.pct_of_peak_sustained_elapsed` |
| Tail/grid parallelism | `launch__waves_per_multiprocessor` |
| Allocated registers | `launch__registers_per_thread` |
| Local-load spill traffic | `l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum` |
| Local-store spill traffic | `l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum` |
| Sampled stall family | `smsp__pcsamp_warps_issue_stalled_*` |

Metric names and availability can vary by architecture. Use `ncu --query-metrics-mode suffix --metrics <base-name>` rather than silently substituting a metric copied from another machine.

### Pass A: parallelism and SM utilization

Start with high-level and mostly launch-derived sections:

```bash
ncu \
  --section LaunchStats \
  --section Occupancy \
  --section SpeedOfLight \
  --kernel-name 'regex:TARGET_KERNEL' \
  --launch-count 1 \
  -o before_parallelism \
  python benchmark.py
```

Read parallelism in this order:

1. **Grid parallelism:** grid size, cluster/CTA size, waves per SM, and partial final wave. Fewer than roughly one full wave or a large fractional tail can leave SMs idle regardless of kernel quality.
2. **SM activity/utilization:** whether SMs are active for most of the kernel and which compute or memory unit reaches the highest percentage of peak.
3. **Theoretical occupancy:** the residency allowed by registers, shared memory, block size, and cluster size.
4. **Achieved occupancy or active warps:** whether the expected resident warps are actually active.

These quantities answer different questions. High occupancy does not guarantee useful issue parallelism, and low occupancy is not automatically bad if the kernel saturates its target pipeline.

Use the result to choose the next pass:

| Observation | Likely next question |
| --- | --- |
| Low SM activity and less than one wave | Increase useful grid parallelism, try split-K, reduce cluster size, or inspect tail imbalance |
| Low theoretical occupancy limited by registers | Check spills and live ranges |
| Low theoretical occupancy limited by shared memory | Reconsider tile or buffer depth |
| Adequate occupancy but low compute/memory utilization | Inspect scheduler eligibility and stalls |
| High tensor/FP pipeline utilization | Inspect instruction mix only if a different pipe should be doing useful work |
| High memory utilization | Inspect traffic/coalescing only if bytes exceed the algorithmic expectation |

For persistent kernels, interpret grid size intentionally: one resident program per SM or cluster can be correct. The relevant question is whether persistent workers remain busy and balanced until the final tile.

### Pass B: scheduler parallelism and latency hiding

If SMs are active but useful pipelines are underutilized, collect scheduler state:

```bash
ncu \
  --section SchedulerStats \
  --section WarpStateStats \
  --kernel-name 'regex:TARGET_KERNEL' \
  --launch-count 1 \
  -o before_scheduler \
  python benchmark.py
```

Focus on:

- active warps per scheduler;
- eligible warps per scheduler;
- issued warps or issue-slot utilization;
- skipped issue slots;
- warp cycles per issued instruction;
- the dominant not-issued states.

Interpretation:

- Many active but few eligible warps indicate unresolved dependencies or synchronization; more nominal occupancy alone may not help.
- Few active warps and skipped issue slots indicate insufficient latency-hiding capacity, often from register/shared-memory limits or a small grid.
- Many eligible warps with `not_selected` samples means the scheduler already has alternatives; reducing that percentage is not a useful objective by itself.
- Healthy issue rate with a saturated target pipeline usually means the kernel is throughput-bound, not stall-bound.

Do not use unchanged occupancy as evidence that a scheduling change failed. In one GB200 attention-backward row kernel, vectorizing two elements per lane reduced latency from 1.228 ms to 0.839 ms while registers per thread, shared memory, and achieved occupancy were unchanged; eligible warps per scheduler and compute/DRAM utilization increased instead. Treat those numbers as a mechanism example, not a portable configuration.

Only proceed to detailed stall attribution when issue slots are being lost.

### Pass C: register pressure and spilling

Use `LaunchStats` for registers per thread and the occupancy limiter. Compare those values with generated-code spill diagnostics. If spilling is suspected, add the local-memory portions of `MemoryWorkloadAnalysis` or query the local NCU version for local load/store metrics.

Check:

- allocated registers per thread and register-limited residency;
- local-memory load/store instructions and sectors;
- L1/L2/DRAM traffic attributable to local memory;
- whether spill traffic changed between the baseline and candidate;
- source/SASS locations with high live-register pressure when source correlation is available.

Nonzero local memory is evidence to investigate, not automatically a performance bug. Confirm that it is compiler-generated spill traffic rather than intentional thread-local storage, then correlate it with latency.

Prefer reducing unnecessary live-range overlap, layout-conversion temporaries, unrolling, or oversized per-thread tiles before forcing a lower register cap. A cap that reduces residency pressure can also create more spills.

### Pass D: instruction stalls and source attribution

If scheduler metrics show issue gaps, collect `SourceCounters` to locate the dominant sampled stall reasons. Do not collect it merely to produce a stall pie chart.

Group the result by mechanism:

| Stall family | What it usually asks you to inspect |
| --- | --- |
| Long scoreboard | Global/local memory dependency, TMA completion, or another long-latency producer |
| Short scoreboard / MIO dependency | Shared-memory, special-function, or short-latency memory dependency |
| Barrier, memory barrier, warp-group wait | Producer/consumer imbalance, excess synchronization, divergent arrival, or late async completion |
| Math-pipe or MIO throttle | Oversubscribed execution pipe or too many narrow memory/shared operations |
| Wait / execution dependency | Serial dependency chain or insufficient independent instructions |
| No instruction / branch resolving | Instruction fetch, large control flow, or divergence |
| Not selected | Usually enough eligible warps; not itself a reason to add occupancy |

Attribute a stall to the producer when the tool provides attributed scoreboard stalls; the instruction waiting may be on a different source line. Compare absolute samples, issued instructions, and total kernel latency—not only percentages, which can rise when another stall disappears.

For a warp-specialized kernel, separate load, MMA, epilogue, and scheduler partitions where possible. A global average can hide one starved critical partition and several idle helper partitions.

### Pass E: instruction mix and pipeline balance

Collect `InstructionStats` when generated code or scheduler results suggest excess instructions. Add `ComputeWorkloadAnalysis` when the question is which execution pipeline is saturated.

Compare baseline and candidate counts for:

- tensor/MMA versus scalar/vector arithmetic;
- global, local, and shared loads/stores;
- layout-conversion shuffles, moves, and shared-memory round trips;
- type conversions, packing/unpacking, and predicate work;
- address/integer arithmetic and loop-control instructions;
- barriers, waits, commits, and fences;
- epilogue instructions relative to useful MMA work.

Instruction count is not latency. A candidate can execute more instructions and still win through better overlap or locality. Look for changes that support the measured performance result: fewer instructions on the limiting pipe, more intended matrix instructions, or a better-balanced mix across available pipes.

### Optional pass: memory behavior

Collect `MemoryWorkloadAnalysis` only when Proton or SpeedOfLight indicates a memory limit, spill investigation needs local-memory traffic, or measured bytes exceed the expected minimum.

Then examine DRAM/L2 throughput and bytes, cache hit rate, requested versus actual sectors, coalescing, and shared-memory bank conflicts. Do not infer efficiency from a high bandwidth percentage alone; excessive traffic can saturate memory while doing little useful work.

## 5. Compare baseline and candidate correctly

Use Proton profiles for the definitive latency and throughput comparison. Use matching NCU sections and the same isolated launch to compare explanations.

Record a compact table:

| Layer | Baseline | Candidate | Meaning |
| --- | --- | --- | --- |
| Proton | latency and GB/s or TFLOP/s | same metrics | Did performance improve? |
| Parallelism | waves, SM activity, occupancy limit | same metrics | Did available work or residency change? |
| Scheduler | active/eligible/issued warps | same metrics | Did latency hiding improve? |
| Resources | registers, spills, shared memory | same metrics | What resource tradeoff changed? |
| Targeted detail | top stalls or instruction categories | same metrics | Does the identified mechanism explain the timing? |

Change one mechanism at a time. A useful explanation connects source change to generated-code change, to a targeted profiler change, to lower Proton latency.

## 6. Benchmark reproducibly

1. Fix the device, inputs, output semantics, stream, and benchmark utility.
2. Compile every compared kernel before measurement.
3. Warm up until compilation and cold-start effects are absent.
4. Ensure the timer provides required device synchronization.
5. Reset mutable state between trials.
6. Use enough repetitions and independent trials to expose noise.
7. Keep cache behavior identical, or report cold and warm cache separately.
8. Cover representative shape classes, including boundary-heavy and ragged cases.
9. Report latency, variability, work formula, effective rate, and complete kernel configuration.
10. For a workload suite, publish per-workload results, the weighting rule, the aggregate statistic, and the count of wins/regressions. Reprofile the exact final dispatch rather than reconstructing its result from stale component measurements.

## 7. Autotune after identifying the bottleneck

Tune only parameters that can affect the established bottleneck:

- grid parallelism: tile sizes, split-K, persistence, scheduling order;
- latency hiding: `num_warps`, stages, input/accumulator buffer depth;
- resource balance: tile shape, epilogue subtile, partition warp/register budgets;
- data movement: layout, swizzle, vector width, TMA or async-copy choice;
- compute: instruction shape, operand placement, accumulation strategy;
- cooperation: `num_ctas` and CGA layout when reuse can repay synchronization.

Reject candidates that violate divisibility, alignment, layout ownership, instruction availability, shared-memory, register, tensor-memory, or target constraints before timing. Do not tune semantic choices such as accumulation precision unless the user explicitly permits that tradeoff.

Use keys that distinguish workload classes with different winners: effective dimensions, dtype/packing, stride or transposition class, causal mode, routing/sparsity class, and architecture when necessary. Avoid keys that do not change launch geometry or the likely bottleneck.

After tuning:

- rerun the full correctness matrix on every selected winner;
- rebenchmark winners outside the tuning loop;
- run the Proton comparison again;
- use only the relevant NCU pass to explain the winning change;
- report the search parameters, constraints, valid count, winner, tuning cost, and held-out results.

A compact Gluon autotune pattern is available in [the API usage reference](api-usage-reference.md#autotuning-pattern), and example-derived search strategies are summarized in [the performance reference](performance-reference.md#autotuning-workflow).

## Evidence labels

Keep claims distinct:

- **Reasoned:** source and data/control-flow analysis.
- **Compiled:** generated IR or target-code confirmation.
- **Executed:** correctness test on a named target.
- **Measured:** Proton/benchmark result with stated methodology.
- **Explained:** targeted NCU evidence consistent with the measured change.
- **Unverified:** blocked by unavailable hardware, dependencies, or permissions.

NCU section names and collection behavior are version-dependent. Consult the local `ncu --list-sections` output and NVIDIA's [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) rather than copying a full metric list from another machine.
