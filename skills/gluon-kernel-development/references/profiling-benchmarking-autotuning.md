# Profiling, Benchmarking, and Autotuning

Use this reference when comparing a Gluon kernel with a baseline or improving an existing kernel. Use [staged correctness checks](correctness-checks.md) to numerically screen candidates and qualify promoted paths.

Start with the requested measurement boundary and the actual production dispatch. Use Proton for baseline and candidate latency, source/generated code to form hypotheses, and constrained tuning to test them. Escalate to PC sampling, intra-kernel instrumentation, or targeted hardware counters only when a specific question remains. Detailed counters may diagnose a baseline, regression, or winner; they are not mandatory for every task.

Proton is the default GPU timing authority, not a substitute for defining the metric. Honor explicit evaluator/tool requirements and label substitutions. Never replace uninstrumented benchmark results with replayed or instrumented duration.

## Find the relevant procedure

- [Measurement contract](#1-establish-the-measurement-contract): timing boundaries, cache policy, hardware and runtime identity.
- [Proton](#2-start-with-proton) and [generated code](#3-inspect-generated-code-before-ncu): initial evidence.
- [Optional NCU diagnosis](#4-use-ncu-as-a-targeted-escalation): parallelism, stalls, instruction mix, and physical traffic.
- [Comparisons](#5-compare-baseline-and-candidate-correctly), [reproducibility](#6-benchmark-reproducibly), and [autotuning](#7-autotune-after-identifying-the-bottleneck): promotion evidence.
- [Project experiment records](experiment-records.md): measured results, hypothesis lineage, and evidence-driven allocation of later experiments.
- [Proton instrumentation](proton-instrumentation.md): partition scopes, handoff events, and PC attribution.

## 1. Establish the measurement contract

Before changing the kernel, record:

- GPU model/identity, architecture, SM count, clocks/power state, and compiler/runtime/profiler versions or commits;
- shape, dtype, strides, alignment, input distribution, and cache policy;
- grid, tile sizes, `num_warps`, `num_ctas`, stages, buffers, layouts, and specialized instructions;
- latency statistic, warmup/repetition policy, and variability;
- effective bytes or FLOPs used to derive throughput;
- whether allocation, descriptor construction, graph capture, split-K reduction, or fused epilogues are inside the timed boundary.

Use `nvidia-smi` or `rocm-smi` to identify the target and operating state. Obtain peak bandwidth and dtype-specific compute throughput from the target's vendor specifications; management tools do not necessarily report all theoretical limits.

Trace entrypoint, effective overrides, descriptors, grid, workspace, launch order, and stream policy. Freeze the source/configuration and deployed baseline before edits. A legacy tuner table or a similarly named kernel may not be the active implementation.

Compile before timing. Match allocation and input-address behavior to the evaluator or application: stable buffers, rotating addresses, fresh outputs, copies, and cache clearing are different contracts. Exclude only setup that is outside the intended boundary; include required padding, packing, initialization, reductions, and pointer updates. Reset mutable state where needed without hiding required per-call work.

Record actual clock/throttle state across trials when practical. A matching nominal clock does not make different GPUs equivalent. Do not change clocks, power policy, or device state without authorization. Retune when the compute-to-memory balance or evaluator contract changes.

### Choose the timing quantity explicitly

| Quantity | Definition | Interpretation |
| --- | --- | --- |
| Kernel-duration sum | Sum of included kernel durations | Executing kernel work; counts overlap multiple times and excludes launch gaps |
| GPU elapsed span | Last included GPU activity end minus first start | Completion interval including internal gaps and concurrent execution |
| GPU active interval union | Length of merged included activity intervals | Time with at least one included activity executing |
| Host enqueue time | Entry to return without final device wait | CPU submission path; can overlap GPU execution |
| Synchronized wall time | Entry through completion synchronization | Application-visible time under that synchronization policy |

Compute gap time as span minus interval union from the same invocation. Sum minus union is overlap multiplicity, not necessarily the duration with two or more active kernels. Do not infer overlap by subtracting medians collected in different runs.

A GPU span excludes CPU work before its first activity and after its last, but includes host-induced gaps between launches. CUDA events can also include submission gaps; correct multi-stream event timing requires joining all branches. Do not add CPU enqueue time to GPU time. Use an unprofiled host control when profiling hooks perturb short CPU paths.

A kernel-only trace cannot claim to cover copies or other unrecorded GPU operations. Verify backend activity coverage, expected launch counts, nesting, and stream IDs; reject incomplete scopes. Test trace accounting with serial, overlapping, gapped, and missing-activity examples.

CUDA graph replay is a separate execution protocol. Use it for performance selection only when it matches the requested runtime, not to conceal eager launch costs. Warmup must cover lazy modules, descriptors, allocations, and profiler startup effects.

### Keep comparator identities separate

Record implementation, source, target, timing boundary, cache policy, aggregation, and statistic for every comparator. An evaluator reference, supplied baseline table, local framework run, published optimized result, and theoretical floor are not interchangeable. Calculate speedups only from compatible measurements; otherwise present them with explicit caveats.

For suites, retain per-workload latency and win/regression counts. Weight arithmetic means by the intended workload distribution; an unweighted mean assumes equal case weight. A geometric mean summarizes multiplicative ratios, not expected latency. The mean of speedups and the speedup of means answer different questions.

## 2. Start with Proton

Proton is the first profiling layer because it can attribute GPU time to named scopes and kernels while carrying the work metadata needed for derived rates.

### Metrics to obtain first

Collect only metrics needed to rank kernels and candidate changes:

| Question | Proton metric or metadata | Interpretation |
| --- | --- | --- |
| Where is GPU time spent? | `time/ms`, `avg_time/ms`, `time/%` | Kernel/scope latency and contribution to the profiled region |
| Is compute work improving? | `flops8`, `flops16`, `flops32`, or `flops64` plus `tflop*/s` | Effective arithmetic rate for the stated work formula |
| Is data movement improving? | `bytes` plus `gbyte/s` or `tbyte/s` | Effective traffic rate for the stated byte formula |
| Is host work material? | `cpu_time` plus an unprofiled host control | Hooks can perturb short launch paths; not GPU execution time |
| Did launch/configuration change? | Triton launch metadata and custom `(pty)` metrics | Tile, grid, stages, CTA count, or other configuration properties |

Scope duration aggregation may be a kernel sum, not elapsed span; inspect the helper/backend before interpreting it. Effective work is algorithmic work, not automatically hardware traffic. State the formula. For example, dense GEMM commonly uses `2 * M * N * K` FLOPs, while a copy counts one read and one write. Correct the formula for causal masking, sparsity, routing, quantization, fusion, padding, and reduction kernels.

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

This snippet demonstrates attribution, not a statistically complete benchmark. Compile/warm outside the measured scope, repeat with the chosen cache policy, and select the statistic explicitly. Host scopes do not instrument device instructions.

View the outcome metrics without collecting hardware counters:

```bash
proton-viewer -m time/ms,tflop16/s gluon_before.hatchet
proton-viewer -m time/ms,gbyte/s gluon_before.hatchet
```

Use `proton-viewer --list` when metric availability is unclear. Filter to the target kernel or scope and save separate before/after profiles. Use the same work metadata in both profiles.

### Proton decision point

Profile the exact dispatch across representative workload classes. Rank total time both by workload and by component, retaining launch counts and effective configurations. Prioritize the intersection that matters to the requested objective, including frequent or latency-critical small shapes. Recompute the ranking after promotion; a new bottleneck can emerge.

- If latency is noisy, fix the benchmark before profiling deeper.
- If effective GB/s is already near the relevant machine bound, prioritize traffic reduction, fusion, or locality rather than more occupancy.
- If TFLOP/s is low, the cause is still unknown: parallelism, dependency latency, instruction mix, spills, memory feeding, or synchronization can all limit compute rate.
- If a candidate is not faster in a clean Proton comparison, do not use NCU to redefine it as an improvement. NCU may still explain the regression.

Proton PC sampling and intra-kernel instrumentation are optional when source attribution or partition timing is needed. See [their separate procedure](proton-instrumentation.md). Their durations/resources are not production benchmarks.

For `triton.testing.do_bench_proton`, inspect the installed implementation: `warmup` and `rep` may be millisecond budgets rather than iteration counts, and the return statistic must be selected explicitly. A helper may use CUDA events to estimate repetitions but report Proton kernel sums. Verify its cache-clear placement and activity coverage. For concurrent elapsed latency, use timestamp spans instead of assuming a scoped duration sum is overlap-aware.

## 3. Inspect generated code before NCU

Inspect the available TTGIR, LLVM IR, PTX/SASS, or AMD target code for obvious structural problems:

- unexpected `gl.convert_layout` lowering, shuffles, or shared-memory round trips;
- scalarized or uncoalesced global operations;
- missing expected MMA, TMA, tensor-memory, vector, or async-copy instructions;
- local-memory loads/stores or compiler spill diagnostics;
- redundant loads, stores, address arithmetic, barriers, waits, or control flow;
- register, shared-memory, and code-size growth between versions.

Generated code forms a hypothesis. It does not establish the runtime bottleneck or prove a speedup. Check final assembly/resources as well as IR: the assembler can introduce spills after PTX generation. Static instruction counts are not dynamic counts or physical traffic.

Confirm that the proposed knob affects the intended operation. Ordinary cache modifiers need not affect TMA, and a vector layout may remain scalarized by alignment or masks. Compare normalized executable instructions/resources separately from binary hashes: debug data and source locations can change hashes without changing execution.

Verify distinct code for factory-generated candidates and correct specialization keys. Configuration names must match their actual parameter role; a value called `stages` that reaches a vector-width parameter is not a pipeline experiment.

## 4. Use NCU as a targeted escalation

Nsight Compute applies to NVIDIA kernels. On AMD, use available ROCm profiling tools for the same diagnostic question and state the substitution; do not require NVIDIA counters. Section and metric availability varies by GPU and NCU version, so inspect the local installation first:

```bash
ncu --list-sets
ncu --list-sections
ncu --query-metrics
```

Do not begin with `--set full`. Hardware counters may require multiple kernel replays; source-level SASS metrics can require software patching. Broad collection increases runtime, perturbs cache/state, and makes before/after comparison harder.

Isolate one warmed representative launch with `--kernel-name`, `--launch-skip`, and `--launch-count`; verify the actual symbol, including generic factory names. Save matched reports when comparing mechanisms. Use the smallest section set that answers the question. If a run hangs, bound retries and try a minimal launch-stat canary plus an unprofiled control; do not increase collection size or reset devices without authorization.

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

These quantities answer different questions. High occupancy does not guarantee useful issue parallelism, and low occupancy is not automatically bad if the kernel saturates its target pipeline. Check physical CTAs versus logical clusters and generated warp counts. If a profiler reports inconsistent derived values, such as infinite waves or zero theoretical occupancy for an executing specialized kernel, verify metadata and report those fields as unreliable rather than tuning against them.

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

Unchanged occupancy does not imply unchanged latency hiding: instruction scheduling or vectorization can improve eligibility and throughput within the same residency envelope.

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

Attribute a stall to the producer when the tool provides attributed scoreboard stalls; the instruction waiting may be on a different source line. Compare absolute samples only under matched exposure and collection settings, plus issued instructions and uninstrumented kernel latency—not only percentages, which can rise when another stall disappears. Match the exact binary/PC and inspect surrounding instructions; a sampled poll or branch identifies a wait site, not automatically the producer causing it. Do not equate different profilers' stall taxonomies.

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

Use the agreed timing authority for the definitive comparison: Proton by default, or the evaluator's required method and boundary when specified. Keep Proton attribution alongside evaluator timings when they measure different quantities; do not substitute kernel-duration sums for a complete-call elapsed span. If collecting NCU evidence, use matching sections and the same isolated launch to compare explanations.

Record only the layers actually collected; omit unavailable counters rather than requiring another profiling pass:

| Layer | Baseline | Candidate | Meaning |
| --- | --- | --- | --- |
| Proton | latency and GB/s or TFLOP/s | same metrics | Did performance improve? |
| Parallelism | waves, SM activity, occupancy limit | same metrics | Did available work or residency change? |
| Scheduler | active/eligible/issued warps | same metrics | Did latency hiding improve? |
| Resources | registers, spills, shared memory | same metrics | What resource tradeoff changed? |
| Targeted detail | top stalls or instruction categories | same metrics | Does the identified mechanism explain the timing? |

Use one-mechanism controls for causal claims. Jointly tuned changes may be valid wins without identifying each knob's contribution; label them as combined changes. A refactored control must be compared with production before assuming it is performance-neutral.

Measure the complete producer/consumer path as well as diagnostic components. Isolated cold-cache medians need not sum to the actual sequence. Concurrent kernels can individually slow down while the full span improves. Compare backend implementations at equivalent precision and complete boundaries, including different preprocessing/fusion costs; a losing bounded search is not evidence of a language-level limitation.

Confirm the deployed artifact against a frozen deployed baseline with the same runner. Do not attribute source-wrapper versus raw-launch timing differences to a kernel change. Changed debug metadata is not a kernel optimization; unchanged-case fluctuations are controls, not wins. State the aggregation formula and workload weights when summarizing a suite.

## 6. Benchmark reproducibly

1. Freeze the baseline and contract. Use the same runtime, hardware state, cache/address policy, and output semantics for paired trials.
2. Complete compilation before benchmarking; parallel CPU compilation is useful, but keep GPU profiling serial to avoid external contention.
3. Warm each path and the profiler, synchronize launch errors, and reset only required mutable state. Do not time sanitizer or intra-kernel-instrumented binaries.
4. Alternate or randomize baseline/candidate order across independent sessions. Record raw samples and an explicit statistic, not only the fastest run.
5. Declare a materiality/noise threshold before selection. Require repeatable paired improvement; use identical-binary controls to detect environmental drift.
6. Recheck finalists with fresh inputs/addresses and independent trials through the actual export. Small screening wins may disappear; retain the simpler baseline when unresolved.
7. Report latency, variation, work formula, effective rate, and full configuration. Separate measured deltas, modeled explanations, and untested cases.

## 7. Autotune after identifying the bottleneck

Tune only parameters that can affect the established bottleneck:

- grid parallelism: tile sizes, split-K, persistence, scheduling order;
- latency hiding: `num_warps`, stages, input/accumulator buffer depth;
- resource balance: tile shape, epilogue subtile, partition warp/register budgets;
- data movement: layout, swizzle, vector width, TMA or async-copy choice;
- compute: instruction shape, operand placement, accumulation strategy;
- cooperation: `num_ctas` and CGA layout when reuse can repay synchronization;
- permitted execution policy: launch order, stream overlap, and worker allocation;
- code generation: legal runtime/static loops, register budgets, and effective cache/packed-operation choices.

Reject candidates that violate divisibility, alignment, layout ownership, instruction availability, shared-memory, register, tensor-memory, or target constraints before timing. Do not tune semantic choices such as accumulation precision unless the user explicitly permits that tradeoff.

Use keys that distinguish workload classes with different winners: effective dimensions, dtype/packing, stride or transposition class, causal mode, routing/sparsity class, and architecture when necessary. Avoid keys that do not change launch geometry or the likely bottleneck.

Persist candidate outcomes with source/configuration, compiler/assembler, target, and protocol identity—not numeric candidate positions. Do not skip a candidate because an older compiler failed a similarly numbered entry. Include actual production and all claimed implementation families; label a bounded or staged search honestly.

For automated or long sweeps, return structured outcomes that distinguish compile failure, runtime failure, incorrect output, timeout, invalid measurement, and valid latency. A failed or unavailable measurement has no speedup. Use bounded subprocess isolation when candidates can hang or poison a device context; after a device error, verify the runner is healthy before accepting further timings. Keep evaluator/oracle changes separate from candidate edits, and rerun controls if the evaluation contract changes.

Tune isolated kernels to shortlist, then combine promising producer/consumer choices and permitted stream policies under the full boundary. Resource and cache interactions mean isolated winners need not compose. Revisit selection after compiler, clocks, precision, runtime, or measurement-policy changes.

After tuning:

- rerun the full correctness matrix on every selected winner;
- rebenchmark winners outside the tuning loop;
- run the Proton comparison again;
- optionally collect matching targeted counters or partition traces if a causal explanation remains necessary;
- report the search parameters, constraints, valid count, winner, tuning cost, and held-out results.

A compact Gluon autotune pattern is available in [the API usage reference](api-usage-reference.md#autotuning-pattern), and example-derived search strategies are summarized in [the performance reference](performance-reference.md#autotuning-workflow).

## Evidence labels

Keep claims distinct:

- **Reasoned:** source and data/control-flow analysis.
- **Compiled:** generated IR or target-code confirmation.
- **Executed:** completed launches and stated numerical checks on a named target; report sanitizer qualification separately.
- **Measured:** Proton/benchmark result with stated methodology.
- **Explained:** controlled ablation, generated-code analysis, or targeted profiler evidence supports a stated mechanism; name the evidence and its limits, rather than implying all hardware causes are proven.
- **Unverified:** blocked by unavailable hardware, dependencies, or permissions.

NCU section names and collection behavior are version-dependent. Consult the local `ncu --list-sections` output and NVIDIA's [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) rather than copying a full metric list from another machine.
