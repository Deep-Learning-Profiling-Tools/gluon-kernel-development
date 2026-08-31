---
name: gluon-kernel-development
description: Develop and optimize GPU kernels with Triton's experimental Gluon language. Use when writing or porting a kernel, choosing Gluon layouts and launch parameters, validating with GPU sanitizers, inspecting generated NVIDIA or AMD code, or profiling and autotuning kernel performance; not for unrelated Gluon compiler-pass work.
---

# Gluon Kernel Development

Use the workflow matching the user's task. Load only the references needed for that workflow:

- [Gluon API usage](references/api-usage-reference.md): read the relevant API section and representative example when implementing a kernel or architecture-specific pattern.
- [Gluon performance](references/performance-reference.md): consult similar tutorials and examples when forming an optimization hypothesis or choosing a tuning strategy.
- [Profiling, benchmarking, and autotuning](references/profiling-benchmarking-autotuning.md): follow the top-down measurement path—Proton outcomes, generated code, selective NCU diagnosis, reproducible benchmarking, then constrained autotuning.
- [Correctness checks](references/correctness-checks.md): apply to every baseline, candidate change, and autotuning winner.
- [Task memory](MEMORY.md): read relevant prior optimization records at the start of every task using this skill and append the completed task's evidence at the end.

The references are self-contained; do not assume a Triton checkout exists. Gluon is experimental, so when a supplied repository or installed package conflicts with the embedded snapshot, follow the user's exact version and state the adaptation.

## Maintain task memory

At the start of every task using this skill, read [Task memory](MEMORY.md) and reuse only entries relevant to the current kernel, target, workload, or optimization mechanism. Treat recorded results as historical evidence, not as current ground truth; revalidate them when versions, hardware, shapes, or semantics differ.

At the end of every task, preserve the template and append one entry using its format. Record:

- the task scope, target, workload, and relevant code paths, symbols, commits, or minimal excerpts;
- the initial assumption and the metric change it predicted;
- correctness and performance ground truth, including the oracle/tolerance, named comparator and timing boundaries, exact-dispatch hotspot ranking, Proton baseline and result, device/enqueue/wall split when relevant, and any generated-code or targeted NCU evidence;
- successful optimizations with measured evidence;
- failed or rejected optimizations, including unchanged/regressed metrics and the reason they were rejected;
- the final outcome, remaining uncertainty, and validation status.

Use `none` when a category was not exercised; do not omit it. Do not label an optimization successful from generated code or NCU alone: require correctness plus an improved Proton comparison. Append corrections instead of rewriting prior entries. Do not store user identity, credentials, sensitive inputs, or large source dumps.

## Write a new kernel

1. **Start from a reference PyTorch version.**
   - Write or identify a clear, runnable implementation that defines inputs, outputs, shapes, dtypes, strides, boundary behavior, numerical semantics, and the expected interface. Keep it simple enough to serve as the correctness oracle.
2. **Implement a Triton version.**
   - Preserve a runnable baseline and tests. Make indexing, masks, broadcasting, tiling, strides, promotion, accumulation precision, reduction order, launch metadata, aliasing, and tolerances explicit.
   - Check it against PyTorch before translation. Treat semantic parity and performance parity as separate goals.
3. **Implement the Gluon version using the API reference.**
   - Read only the relevant sections of [Gluon API usage](references/api-usage-reference.md), then adapt the closest example patterns for imports, `@gluon.jit`, launchers, grids, layouts, memory operations, and tests.
   - A Triton-to-Gluon translator may bootstrap supported constructs, but its output still requires review. Audit every mask and boundary path, and make register/shared-memory layouts, swizzles, operand layouts, buffers, pipelines, synchronization, and architecture-specific operations explicit.
   - Keep the simple port working and compare it against both references with [Correctness checks](references/correctness-checks.md) before target-specific optimization.
4. **Make compile-time and layout choices explicit.**
   - Use `gl.constexpr` for compile-time choices. Introduce layouts at tile-construction points and keep `num_warps` and `num_ctas` consistent with them.
   - For each tile, determine its logical shape, element type, contiguous dimension, lane/warp ownership, storage space, and per-thread register cost.
   - Begin with synchronous global-memory operations. Add shared memory, async copies, MMA/TMA/tensor-memory operations, warp specialization, persistence, or multi-CTA cooperation only when required by the algorithm or supported by a measured hypothesis.
   - After [Correctness checks](references/correctness-checks.md) pass, compare the unchanged Triton baseline and Gluon kernel with the same Proton scopes, work formulas, inputs, and cache policy. Escalate to selective NCU profiling only when a measured difference needs explanation.

## Improve an existing kernel

1. **Establish a correct Proton baseline.**
   - Apply [Correctness checks](references/correctness-checks.md), then define the measurement contract in [Profiling, benchmarking, and autotuning](references/profiling-benchmarking-autotuning.md): target, workload, cache policy, timed boundary, warmup/repetitions, complete kernel configuration, and byte or FLOP formula.
   - Use Proton first for `time/ms`, `avg_time/ms`, effective GB/s or TFLOP/s, and relevant launch/configuration metadata. Always report latency with the rate and keep Proton as the authoritative before/after measurement.
   - Name every comparator and timing boundary. Do not conflate an evaluator reference, a supplied baseline column, a locally measured framework baseline, a theoretical or published target, and the current kernel. Compute speedups only from compatible measurements.
   - Profile the exact dispatch over the representative workload suite. Rank total time by workload and by kernel/component before selecting a hot path; retain per-workload results so an aggregate win cannot hide an important regression.
   - Use `nvidia-smi` or `rocm-smi` to identify the GPU and operating state. Derive theoretical bandwidth and dtype-specific compute bounds from that configuration and vendor specifications; management tools may not expose every peak directly.
2. **Inspect the generated GPU code.**
   - Inspect available compiler IR and PTX/SASS or AMDGPU/GCN for layout conversions, scalarized or uncoalesced accesses, redundant traffic, local-memory operations or spills, missing expected instructions, excess synchronization, or avoidable control flow.
   - Form one bottleneck hypothesis at a time. Generated code motivates a change; measurements establish whether it helped.
3. **Use NCU as a selective diagnostic layer.**
   - On NVIDIA, isolate one representative kernel launch. Do not start with `--set full` or a broad metric list; collection replay and instrumentation can perturb the workload.
   - First examine grid waves and tail effects, SM utilization, theoretical and achieved occupancy, and active/eligible/issued warps using the parallelism sections described in [Profiling, benchmarking, and autotuning](references/profiling-benchmarking-autotuning.md).
   - Collect only the next section justified by that result: scheduler states for lost issue slots, local-memory traffic for suspected spilling, source counters for dominant stalls, instruction statistics for mix/pipeline imbalance, or memory analysis for excessive traffic.
   - NCU duration is explanatory, not the performance verdict. On AMD, use the closest ROCm profiler capabilities and state the substitution.
4. **Apply optimizations one at a time, then autotune.**
   1. Consult similar kernels in [Gluon API usage](references/api-usage-reference.md) and relevant strategies in [Gluon performance](references/performance-reference.md).
   2. Choose deliberately between non-persistent and persistent scheduling. For matrix-multiplication-related kernels, try persistence to hide or amortize prologue and epilogue latency, and retain it only when representative Proton measurements improve.
   3. Avoid layout conversions by keeping producer, consumer, memory, and instruction layouts compatible end to end. Move or combine unavoidable conversions so they are not repeatedly paid in the hot loop.
   4. Define autotuning knobs last. Constrain the search to parameters that can affect the identified bottleneck and reject invalid layout, alignment, instruction, shared-memory, register, tensor-memory, and target combinations before timing.
   - For multi-kernel or shape-dispatched entry points, optimize the measured Pareto-dominant workloads and components first. Consider tile aspect ratio, vector width, warp count, residency of reused auxiliary data, and overlap of independent work as separate hypotheses; measure the complete API as well as the changed kernel.
   - Keep numerical semantics fixed unless the user explicitly permits a tradeoff. An apparently faster fused intermediate, workspace, atomic reduction, or lower-precision resident value is invalid if it changes the required rounding or accumulation contract.
   - After each change, rerun [Correctness checks](references/correctness-checks.md), inspect generated code and resources, and repeat the Proton benchmark. Keep only faster, correct candidates.
   - For retained candidates, repeat only the matching NCU pass with identical collection settings on baseline and candidate. Connect the source change to generated-code and profiler changes. Proton determines whether performance improved; NCU explains why.

## Correctness checks

Apply [Correctness checks](references/correctness-checks.md) to a new kernel, a Triton-to-Gluon port, the pre-optimization baseline, every candidate change, and every autotuning winner.
