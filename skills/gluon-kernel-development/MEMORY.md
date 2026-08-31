# Gluon Optimization Memory

## Entry template

```markdown
### YYYY-MM-DD — <kernel or task name>

- **Task scope:** <what was requested and what was in scope>
- **Target and workload:** <GPU/architecture, software version, shapes, dtypes, strides, input distribution, cache policy>
- **Comparators and timing boundaries:** <name each reference/baseline/target; steady device, enqueue, wall, aggregation and weighting rules>
- **Relevant code:** <repository/commit, file paths, symbols, and minimal excerpts or patch summary>
- **Initial assumption:** <suspected bottleneck, proposed change, and predicted metric effect>
- **Ground truth:**
  - Correctness: <oracle, representative inputs, tolerance, sanitizer status>
  - Baseline: <compatible before/after Proton latency and GB/s or TFLOP/s with work formula>
  - Hotspot ranking: <time by workload and kernel/component for the exact dispatch, or none>
  - Timing split: <steady device, CPU enqueue, isolated synchronized wall, or none>
  - Diagnosis: <generated-code observation and targeted NCU/ROCm evidence, or none>
- **Successful optimizations:**
  - <change; why it worked; before/after Proton result; supporting code/profiler evidence>
- **Failed or rejected optimizations:**
  - <change; unchanged or regressed result; why it was rejected>
- **Final outcome:** <selected implementation/configuration and end-to-end result>
- **Remaining uncertainty:** <unverified targets, shapes, mechanisms, or none>
- **Validation status:** <reasoned, compiled, executed, measured, explained, and/or unverified>
```
