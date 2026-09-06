# Correctness Checks

Validation is staged, not skipped. Numerical acceptance, synchronization safety, and runtime-interface behavior are separate obligations.

## Define the numerical contract

Use the supplied oracle and acceptance rule. If unspecified, state and justify tolerances before tuning; do not relax them to promote a candidate. Record comparison dtype, absolute/relative error rule, whether every element or a specified fraction must match, nonfinite handling, shapes, and output dtypes. A low average error does not imply elementwise acceptance.

Separate input/storage precision, MMA operand precision, accumulator precision, intermediate casts, reduction order, and final output rounding. A narrower intermediate can change cancellation and overflow even when MMA still accumulates in FP32. Explore precision changes only within explicitly permitted semantics.

For a contraction rewrite, annotate shapes and free/reduced axes in pseudocode. Move a factor outside a reduction only if independent of that axis; a weight or mask between GEMM and reduction may prevent a proposed reorder. Test the identity at high precision, then test the actual finite-precision output through all downstream operations.

Cover representative supported inputs: small and large shapes, exact tile multiples, ragged boundaries, stride/alignment classes, and architecture-specific branches. Include cancellation, small/large magnitudes, zero inputs, empty dimensions, NaNs/Infs, and aliasing only as applicable to the contract. Multiple random seeds alone do not certify the full numeric range.

Exercise every dispatched family and fallback. Include the production dependency graph for concurrent paths; an aligned or serial pass does not qualify a ragged or concurrent branch. Add a focused regression for each correctness bug fixed.

## Stage validation with the search

| Stage | Required evidence |
| --- | --- |
| Baseline | Trusted full-output comparison; record existing sanitizer limitations |
| Every candidate screened for promotion | Compile and launch on target, synchronize errors, compare complete outputs through downstream consumers before timing |
| New memory, async, aliasing, or synchronization design | Run supported sanitizers early on representative boundaries before an expensive sweep |
| Finalist | Fresh inputs/seeds, boundary cases and repeated calls; retest the combined pipeline |
| Promoted artifact | Full supported regression matrix, relevant supported sanitizers for changed paths, runtime-interface checks, and independent uninstrumented performance confirmation |

Do not silently use sampled output positions as final numerical qualification. For large references, chunk the oracle while still checking every element. A numerically failing candidate is ineligible; any diagnostic timing of it must be explicitly separated from the eligible search.

Unchanged binaries may reuse documented qualification when their launch, memory, and synchronization contracts are unchanged. A new grid, descriptor, workspace alias, or stream policy needs the affected checks even with identical executable instructions. Do not claim all candidates were sanitizer-tested when only representatives were.

## Sanitizers and their limits

Use supported ConSan, GSan, and FPSan modes for Gluon paths:

- ConSan checks concurrency/synchronization properties.
- GSan checks global-memory access/race properties.
- FPSan instruments floating-point operations with payload semantics. Instrumented values are not ordinary numerical outputs; use the installed tool's supported payload/determinism checks, separately from the uninstrumented oracle. Cross-implementation payload equality is not universally valid after changing reduction order.

Native code is not covered by Gluon instrumentation. Use applicable native memory/race/synchronization tools and report their coverage separately. Tool availability and supported operations vary by target/version.

Preserve the first failure and minimize it with an unchanged baseline and controlled variants. Inspect actual access width, physical ownership, barrier protocol, and tool implementation before attributing a report to the sanitizer. An error in both baseline and candidate is not automatically a false positive. A clean isolated rerun does not resolve an intermittent failure.

Resource exhaustion, shadow-memory granularity, epoch overflow, unsupported instructions, and instrumentation hangs are distinct limitations. A diagnostic with different storage or synchronization validates that diagnostic, not the original binary. Bound retries; report unresolved findings and do not silently promote an unqualified path. If an existing limitation prevents full qualification, retain the baseline or obtain an explicit exception.

When the supported sanitizer API allows resetting tracking, do so only between independent tests after releasing tracked allocations—not inside a dependent computation or while live tracked state remains. Keep oracle allocations outside an instrumented pool if necessary without excluding kernel inputs, workspaces, or outputs from tracking.

## Memory and synchronization proof obligations

- Use uninitialized allocation only when every consumed element is written first. Atomic accumulation destinations require their identity initialization. Mask unwritten padding on all consumers or initialize it.
- For shared views, reason about the logical elements actually accessed and their physical aliases. Do not assume operations touch layout padding outside the descriptor's elements.
- For a ring, identify each producer/consumer, arrival count, phase transition, and earliest safe reuse. All consumers must finish before overwrite, including asynchronous readers.
- Keep documented generic/async proxy fences and completion waits. Release a subregion early only with independent ownership and synchronization for that region.
- Remove barrier invalidation only after proving barrier storage stays dead until exit or a valid later lifecycle transition. Source-level final use alone does not prove that compiler-allocated storage is not reused.
- Scratch/output aliasing requires disjoint ownership and read-before-overwrite across CTAs, valid alignment/strides, and preserved output lifetime. Reduced allocation size is not proof of reduced traffic.

## Validate the callable and deployment artifact

Check the contract through the actual entrypoint, not only isolated device functions:

- shape/dtype/stride requirements and supported scalar values;
- fresh outputs where promised, preservation of earlier outputs, and rereading in-place-mutated inputs;
- repeated calls, permitted aliasing, and absence of stale input-dependent cached results;
- nondefault caller streams, dependency joins, workspace lifetime, and immediate downstream consumers;
- warmed graph capture/replay when supported; no unsafe host work or cross-call workspace reuse;
- source/deployed-artifact equivalence, full launch grids, descriptors, and dynamic target-dependent worker counts.

For optional precompiled exports, record GPU ISA, driver/toolchain and host ABI requirements, launch attributes, and source/compiler hashes. Test the exported wrapper independently; neither import success nor source correctness certifies deployment compatibility.

If a target or tool is unavailable, run meaningful CPU, syntax, compile-only, and supported checks and explicitly state what remains unverified. Sanitizer runs complement the numerical oracle; neither replaces the other. Never use instrumented latency or resource usage to claim production performance.
