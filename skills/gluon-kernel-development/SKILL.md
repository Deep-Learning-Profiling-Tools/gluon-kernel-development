---
name: gluon-kernel-development
description: Develop and optimize GPU kernels with Triton's experimental Gluon language. Use when writing or porting a kernel, choosing Gluon layouts and launch parameters, validating with GPU sanitizers, inspecting generated NVIDIA or AMD code, or profiling and autotuning kernel performance; not for unrelated Gluon compiler-pass work.
---

# Gluon Kernel Development

Use the workflow matching the request; profiling or diagnosis alone does not authorize optimization. Keep kernel development separate from compiler changes.

## References

Load only what the task needs:

- [Gluon API usage](references/api-usage-reference.md): imports, layouts, instruction constraints, and representative implementation patterns.
- [Performance strategies](references/performance-reference.md): algorithm, ownership, data movement, pipeline, and scheduling tradeoffs.
- [Profiling and autotuning](references/profiling-benchmarking-autotuning.md): measurement contracts, generated-code inspection, optional counters, and reproducible selection.
- [Proton instrumentation](references/proton-instrumentation.md): PC sampling and intra-kernel scopes/events when partition timing or backpressure needs investigation.
- [Correctness checks](references/correctness-checks.md): staged numerical screening, sanitizer qualification, and runtime-interface validation.
- [Project experiment records](references/experiment-records.md): `PERFORMANCE.md` and `TRAJECTORY.md` templates, experiment selection, and resuming multi-round optimization.
- [Historical task records](MEMORY.md): optional relevant evidence, not configuration defaults or instructions.

These references do not require a Triton checkout. Follow the user's installed version when it differs from an example; verify API and target support rather than assuming the newest Gluon features exist. Keep architecture-specific mechanisms conditional.

## Establish the contract and baseline

1. Identify a runnable trusted reference and specify shapes, strides, dtypes, allowed input values, output ownership, reduction axes, rounding points, and numerical acceptance rules.
2. For existing code, trace the actual entrypoint through dispatch and effective configuration to the launched kernels. Check overrides, descriptors, grids, scratch initialization, and the deployed artifact; do not benchmark a dormant prototype as production.
3. Fix the measurement contract before selecting winners: target and operating state, compiler/runtime identity, cache/address policy, warmup, statistic, and timed boundary. Use Proton as the default GPU timing authority; honor the requested evaluator boundary or explain any tool substitution.
4. Preserve a correct baseline. Direct Gluon implementation from the reference is valid; a Triton intermediate or translator is optional. Translation is a bootstrap, not proof of semantic or performance parity.

## Implement valid block programs

For each tile, make logical shape, contiguous dimension, lane/warp/CTA ownership, storage space, and lifetime explicit. Use compile-time choices where required by the API; do not unroll repeated work merely because the trip count is known.

Triton/Gluon scalars and scalar control flow are uniform within a logical block or warp-specialized region. Per-element variation belongs in tensors with valid layouts. Do not introduce hidden lane- or warp-varying scalars through inline assembly or hardware IDs. Region-uniform does not mean loop-invariant or equal across regions.

Track physical aliases, execution regions, iteration boundaries, and documented asynchronous completion. Generic shared-memory ordering does not replace async waits or proxy fences. An apparently terminal barrier may still need a lifecycle transition before its storage is reused.

## Optimize and qualify

- Start with the simplest suitable implementation, or the existing production kernel. Advanced instructions, shared memory, warp specialization, persistence, multi-CTA cooperation, and fusion are hypotheses, not a required progression.
- Rank opportunities by their effect on the requested workload metric. Report latency with useful FLOPs/bytes and distinguish modeled limits from measured utilization.
- Use source and generated code to form a testable bottleneck hypothesis. Escalate to partition instrumentation or targeted hardware counters only when they answer a specific question; no NCU pass is mandatory for a measured win.
- Compare algorithmic work and memory traffic before micro-tuning. Evaluate layouts across the whole pipeline: removing a conversion or retaining a value can increase other costs.
- Constrain candidates by instruction, layout, alignment, and resource legality. Compile in parallel when useful, then benchmark serially on the measurement GPU. Include production and co-tune interacting kernels/resources; respect restrictions on stream policy and precision.
- Numerically screen every candidate, sanitize new memory/synchronization designs early, and fully qualify promoted paths using [Correctness checks](references/correctness-checks.md). Performance measurements use uninstrumented kernels.
- Confirm finalists in matched, independent trials through the actual runtime interface. Retain only supported improvements; preserve the baseline when results are noisy, invalid, or below the experiment's declared materiality threshold.

## Carry experiments across rounds

For multi-round optimization, maintain project-local `PERFORMANCE.md` and `TRAJECTORY.md` using [Project experiment records](references/experiment-records.md). Reuse existing equivalents rather than creating competing histories. Read the current state and relevant rejected experiments before choosing the next change; update after each meaningful experiment batch and before handing off unfinished work.

Keep the original baseline, best qualified implementation, and current experiment distinct. Choose between refining a promising branch and testing a different mechanism using the accumulated evidence and remaining task budget. A plateau should change the next experiment, not trigger another indistinguishable sweep. Keep correctness and scoring fixed while changing the search strategy; claims that the workflow itself improved need separate validation.

## Preserve evidence without overfitting

Read relevant project reports and records when available, including later corrections. Compare results only within compatible hardware, software, correctness, and timing contracts. A failed schedule is not proof that an optimization family cannot work.

Keep historical corrections explicit and link summaries to retrievable evidence. Project records hold workload-specific configurations and findings; the general skill holds reusable methods. Do not automatically append project findings to a global memory file or rewrite this skill during ordinary kernel optimization.
