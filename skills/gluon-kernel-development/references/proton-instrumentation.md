# Proton PC Sampling and Intra-Kernel Instrumentation

Use this reference when a GPU timeline and generated code leave a specific dependency or partition imbalance unexplained. For ordinary before/after timing, use [profiling and autotuning](profiling-benchmarking-autotuning.md). Instrumentation is optional and must not silently change the computation or compiler.

## Choose the observation

| Question | Suitable observation | Limitation |
| --- | --- | --- |
| Which instructions are often stalled? | PC sampling on the exact kernel | Statistical observations, not elapsed time per source line |
| When does each partition start and finish? | One boundary range per partition | Gives envelopes, not individual pipeline stages |
| Which work sets the pipeline cadence? | Fine-grained scopes inside partitions | Recording can perturb scheduling and resources |
| When is a produced buffer consumed or reusable? | Events spanning producer/consumer regions | Includes queueing, not just hardware operation latency |

Keep an uninstrumented baseline with identical numerical semantics and launch configuration. Record profiler/compiler versions, collection settings, source and binary identity. Start with a small number of warmed launches; increase only if sample coverage is insufficient. A short launch may still require multiple replay passes in a counter profiler.

## PC-to-source attribution

Match sampled PCs to the exact runtime binary and surrounding SASS or AMD instructions. Use debug-line records when available, but do not equate a source line with a single instruction. A sample on a branch/NOP in a wait loop can reflect the preceding barrier poll, not an adjacent global load. Compiler-generated register allocation or convergence barriers are different from user data-ready barriers.

Separate total samples, stalled samples, and not-issued samples; state the denominator. Compare counts only with compatible collection duration, sampling settings, target, and exposure. A stall percentage can increase because another stall disappeared. Proton and NCU categories are not interchangeable.

If source attribution collapses to a kernel frame, report that limitation. Targeted NCU or disassembly correlation is an optional next step, not permission to invent line-level attribution. If profiling hangs, try a bounded minimal canary and an unprofiled control before collecting more metrics; do not repeatedly launch a failing profiler or reset a device without authorization.

## Scopes within regions, events across regions

Inspect the installed Proton language and its examples before instrumenting; event APIs and supported backends change. In versions exposing `triton.profiler.language`, synchronous scopes use `pl.scope(name)` or matched `pl.enter_scope` / `pl.exit_scope`. Asynchronous ranges use an opaque `pl.allocate_event(name)` handle consumed by `pl.start_event` and `pl.end_event`.

- Keep a scope's entry and exit in the same execution region with balanced nesting. Scope issue, wait, metadata processing, accumulator drain, reduction, and store separately when those distinctions answer the question.
- Use events for handoffs across warp-specialized partitions or loop iterations. Start before publication/issue and end after the matching consumer wait; do not replace synchronization with a profiling event.
- Distinguish outstanding ring slots and match their dynamic instances according to the installed event pairing semantics. Reusing one handle for overlapping independent transactions can make pairing ambiguous.
- Select representative warps through supported profiler configuration. Verify one intended start/end producer-consumer pair; do not create hidden lane-varying scalar control flow to select recorders.
- Preserve buffer indices, phases, barriers, arrival counts, and output computation. Revalidate output correctness after adding records.

An issue-to-consumer event includes transfer/computation, queueing, and the time before the consumer reaches its wait. It is not a direct measurement of TMA or MMA hardware latency. Likewise, an empty-buffer wait can be downstream backpressure rather than slow input loading.

## Bound collection and validate the window

Begin with partition boundaries and refine only the critical region. For a bounded observation period, use the profiler's supported collection/window or circular-buffer mechanism. Do not add arbitrary source-level iteration sampling when a continuous window is required.

Check dropped records, incomplete pairs, clock overflow, expected participant counts, and retained boundaries. A circular buffer may legitimately discard its prefix, but each warp can retain a different window. Compute overlap/idle fractions only over a common, sufficiently complete window; do not interpret missing records as idle time. Sparse observations do not support whole-window utilization claims.

Confirm whether timestamps are cycles, global time, or scaled display units. Convert cycles only with a justified clock rate; do not assume a trace viewer's displayed microseconds use the actual device frequency. Cross-SM/CTA comparisons require a documented common clock or calibration.

## Interpret pipeline behavior

Follow the dependency chain in both directions: input-ready, input-empty, accumulator-ready, accumulator-empty. Inspect startup, steady-state cadence, and drain separately. High overlap can coexist with a slow epilogue that controls buffer reuse and stalls the MMA and load partitions. Do not sum overlapping scope durations as launch time.

Recording itself adds instructions and may change registers, spills, shared memory, and code layout. Compare coarse and fine instrumentation for perturbation. Use the trace to form a scheduling hypothesis, then test that hypothesis in uninstrumented Proton measurements. CUDA events around an instrumented launch still measure the instrumented launch; they cannot recover its original execution time.

## Instrumentation/compiler incompatibility

Preserve the exact failing source and IR. A segment carried through CFG lowering is not necessarily semantically dependent on a loop iteration. Inspect the installed pass pipeline rather than prescribing instrumentation before or after warp-specialization lowering universally.

Do not alter compiler pass order as a routine profiling workaround. If compiler work is authorized, rebuild and test the affected instrumentation/warp-specialization boundaries, plus the original numerical kernel. Passing one test snapshot does not prove all future pipelines support that ordering.

A simplified or statically unrolled diagnostic clone can answer a narrow ordering question, but it is not the original kernel. Label changed semantics/scheduling and do not use its latency or overlap as exact production evidence. Keep such experiments separate from the deployed implementation.
