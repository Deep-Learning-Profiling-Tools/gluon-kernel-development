# Correctness Checks

Use this procedure for a new kernel, a Triton-to-Gluon port, the pre-optimization baseline, every candidate optimization, and every autotuning winner. Complete it before making or accepting performance claims.

1. **Include representative inputs.**
   - Cover the workload distribution, not only one convenient shape: tiny inputs, exact tile multiples, ragged or prime dimensions, supported dtypes and accumulation modes, representative strides and transposes, non-contiguous inputs when supported, and every architecture-specific path.
   - Include boundary and stress cases required by the contract, such as empty dimensions, extreme values, NaN or Inf, aliasing, repeated execution, partial tiles, and asynchronous or multi-CTA paths.
   - For a dispatched implementation, exercise every direct, persistent, tensor-memory, fused, fallback, and architecture-specific branch. When work overlaps across streams, include concurrent-stream tests with the production dependency graph.
2. **Require the end-to-end output comparison to fall within tolerance.**
   - Import, compile, and launch on the intended target, then compare the complete output against the trusted PyTorch or Triton reference. Derive absolute and relative tolerances from the dtype, accumulation precision, reduction order, and numerical contract.
   - Report the comparison method and observed error. Do not infer correctness from a single aligned shape, selected intermediate values, or successful compilation alone.
3. **Run ConSan, GSan, and FPSan.**
   - Use ConSan to detect concurrency and synchronization issues, GSan to detect global-memory issues, and FPSan to detect floating-point issues. Run each supported sanitizer over the representative input matrix and stress repeated execution where races may be intermittent.
   - Investigate every sanitizer finding, preserve a reproducing input, and add a focused regression for each bug fixed. A sanitizer-clean run complements but does not replace the end-to-end comparison.
   - Report sanitizer status per path and workload class. An aligned-path pass does not clear a ragged masked store, and a direct-kernel pass does not clear a persistent or concurrent-stream path. Keep an unresolved report explicitly unresolved; do not roll partial results into a single "sanitizers passed" claim.
   - Some FPSan modes replace or transform floating-point payloads, so ordinary numerical comparison may not be meaningful during that run. In that case report only that the intended paths launched under FPSan, and obtain numerical correctness from the unsanitized end-to-end oracle. Do not label an FPSan launch as a numerical pass.
   - If a sanitizer, target, or hardware path is unavailable, run the meaningful import, syntax, compile-only, CPU-reference, and supported sanitizer checks that remain. Explicitly label the omitted checks and runtime correctness as unverified where applicable.
