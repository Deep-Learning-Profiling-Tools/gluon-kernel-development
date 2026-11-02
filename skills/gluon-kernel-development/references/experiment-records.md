# Project Experiment Records and Search Decisions

Use this reference for multi-round kernel optimization, resuming a campaign, or improving an optimization workflow. It supplements the [measurement procedure](profiling-benchmarking-autotuning.md) and [correctness gates](correctness-checks.md); it does not replace them.

## Two project records

Default to `PERFORMANCE.md` and `TRAJECTORY.md` in the target project's root for substantive optimization work. Create missing records when starting that work. A one-off explanation or profiling question does not require creating a campaign. Honor project naming conventions and reuse equivalent records. If `MEMORY.md` already contains history, link its relevant sections instead of copying or rewriting that history.

| Record | Purpose | Update point |
| --- | --- | --- |
| `PERFORMANCE.md` | Measurement contract, baseline and qualified incumbent, per-case results, aggregate metric, validation coverage, evidence locations | After a meaningful measurement batch, confirmation, promotion, or correction |
| `TRAJECTORY.md` | Current objective/state, hypothesis lineage, attempted mechanisms, conclusions and their limits, branch decisions, next experiment | After each meaningful experiment batch or change of direction, and before handoff |

Use shared experiment IDs to connect decisions to measurements. Summarize a sweep as a batch with its search coverage; keep individual configurations and samples in an artifact file when useful. Do not add thousands of Markdown rows for a parameter grid. Keep the current state near the top and dated history below. Correct an earlier conclusion explicitly rather than silently replacing it.

Preserve source/configuration or a patch and the artifact identity for the baseline and promoted candidates. Record the launch wrapper as well as the binary. Raw logs belong in the project's designated artifact location. If scratch artifacts may expire, retain the commands and essential results in the records and mark missing evidence honestly. Respect requested cleanup; never leave a summary implying a deleted artifact is still available.

## PERFORMANCE.md template

Adapt fields to the workload. Leave unmeasured values explicitly unmeasured.

```markdown
# Performance

## Current qualified result
- Objective and exact aggregate formula / workload weights:
- Original baseline: entrypoint, source/config/binary identity
- Best qualified implementation: entrypoint, identity, reproduction command
- Target and software: GPU, operating state, driver, compiler/runtime
- Timing contract: authority, boundary, cache/address policy, warmup,
  repetitions/statistic, independent trials, materiality threshold
- Correctness contract and validation commands:
- Latest promotion / unresolved limitations:

| Case / shape / dtype | Baseline latency | Candidate latency | Paired speedup | Variation / trials | Validation | Experiment |
| --- | --- | --- | --- | --- | --- | --- |

## Experiment E001 — date — hypothesis
- Parent and candidate identities; exact configuration / command:
- Coverage: proposed, compiled, numerically valid, timed, confirmed counts
- Result: measured per-case and aggregate change; units and uncertainty
- Validation: checks actually run, failures, missing coverage
- Decision: screen only / promote / reject / inconclusive
- Evidence: sample, code, profile and failure-log locations
```

Report useful FLOPs/bytes and roofline estimates only with their formulas and target assumptions. Keep theoretical headroom separate from measured traffic/utilization. A local surrogate comparator is labeled as such, never as an upstream score. A screening winner is not the qualified incumbent. Include regressions and unchanged-case controls when evaluating a suite.

## TRAJECTORY.md template

```markdown
# Optimization Trajectory

## Resume here
- Objective, constraints, remaining user-specified budget:
- Original baseline / best qualified implementation / working experiment:
- Current bottleneck hypothesis and supporting evidence:
- Last completed experiment and decision:
- Running jobs, owned artifact paths, and blockers, if any:
- Next experiment, exact command or implementation change, expected signal:

## Hypothesis queue
| ID | Parent | Mechanism / affected cases | Predicted benefit and cost | Cheapest discriminating experiment | Status |
| --- | --- | --- | --- | --- | --- |

## E001 — date — decision record
- Hypothesis and prediction:
- Change and scope; why this experiment was selected:
- Observation: link to PERFORMANCE.md and raw evidence
- Interpretation: supported / contradicted / unresolved; alternative explanation
- Decision and next action:
- Revisit only if: changed assumption, new mechanism, or missing evidence
```

Keep failures specific: an illegal tile, an incorrect synchronization design, an unchanged generated binary, and a valid but slower schedule imply different next steps. A negative result applies to the tested implementation and contract. State the coverage boundary before generalizing to an algorithm family or language.

## Select the next experiment

Maintain a small queue of materially different mechanisms, each with an expected observable effect. Prioritize expected improvement to the requested aggregate, plausibility, and experiment cost. For a weighted total time, a case's opportunity is its weighted time saved, not its standalone speedup. For grouped or geometric scoring, recompute the actual formula. Low SOL alone does not determine priority.

Probe the mechanism before a broad sweep. Check whether the compiler emitted the intended change; then screen correctness and latency. Refine a branch when its evidence supports the mechanism or a concrete fix addresses its failure. When repeated variants yield no distinct code or no repeatable improvement, return to the incumbent and test another hypothesis. A slower candidate may still be a useful diagnostic control; keep that conclusion separate from promotion.

Reserve effort for independent confirmation and integration. A branch checkpoint can be a small candidate batch, an unresolved failure, or several inconclusive measurements; choose it to fit the task rather than imposing a universal attempt count. Ending an unproductive branch does not mean the overall task is complete. Explain what evidence would justify reopening it.

## Improve the search process deliberately

Distinguish the kernel artifact from the policy selecting experiments. The former is measured in runtime and correctness; the latter can be compared by qualified quality at equal evaluation/time budget or cost to reach the same quality. More attempts alone do not demonstrate a better policy.

When workflow improvement is requested, review trajectories for recurring wasted work: duplicate candidates, a mistaken bottleneck, fragile evaluation, or forgotten constraints. Change the relevant procedure and check it on fresh tasks or withheld trajectories with the evaluator fixed. Historical replay can compare decisions only on recorded outcomes available at each decision point; it cannot predict an untried kernel's speed or substitute for fresh GPU confirmation. Do not tune a policy using future outcomes from its validation trajectory.

Keep summaries compact and link exact evidence. Read the current state and relevant failure records first, retrieving full logs only for the question at hand. This saves repeated investigation without discarding qualification evidence. These records require no particular agent framework, automatic delegation, or background execution.

## Research basis

Reviewed 2026-11-02. The procedures above are an adaptation for this skill, not a reproduction or a claim of the projects' reported speedups.

- [DREAM-RSI](https://github.com/google-research/dream-rsi/blob/8ec35bd2538220517ce1bfca4282db21b8c518db/README.md): separates a changing exploration policy from a fixed agent/evaluator and tests policies against archived exploration trees. Motivates explicit branch/refinement decisions and separate validation of search improvements.
- [Kernel Design Agents: workflow](https://github.com/NVlabs/kda/blob/acdd79343c5e9d0c7cb96289f26fd3f1051ce785/docs/agent-flow.md): separates reusable guidance from task workspaces, and records candidate lineage, evaluation evidence, and promotion/rejection decisions. The two Markdown templates here are this skill's project convention.
- [KernelAgent](https://github.com/meta-pytorch/KernelAgent/blob/e0647170da36ef9b059ac0bd3d60103aa4ed378b/README.md): combines hardware-guided diagnosis, candidate verification, benchmarking, and retention of the best result. Its specific orchestration, profiling requirements, and SOL stopping threshold are not adopted as universal rules.
- [SoL-Pi](https://github.com/NVlabs/SoL-Pi/blob/219568034fa54ed121ede80961655e33dfb9d0e3/README.md): preserves original observations while reducing repeated context and long-log reading. Motivates compact summaries with retrievable evidence; no Pi extension installation is required.
