# Gluon Performance Strategy Reference

This tuning guide combines tutorial patterns with general lessons from measured kernel experiments. The example inventory covers the 14 Gluon tutorials and every Python module under `python/examples/gluon`. Tutorial guidance uses the snapshot documented in [api-usage-reference.md](api-usage-reference.md); the complete-example inventory was reviewed at Triton commit `c349ce522e996cf0662249caa47b5d97a1748330` (2026-08-30).

Treat every tile size, stage count, warp count, register budget, and scheduler threshold as an example-specific hypothesis. Preserve the mechanism and constraints, then remeasure on the target GPU and representative workloads.

## Find a strategy

| Tuning question | Section | Strongest examples |
| --- | --- | --- |
| What should be measured? | [Measure the bottleneck](#measure-the-bottleneck) | attention, convolution, matmul, MoE |
| Can work or intermediate storage be eliminated? | [Algorithm and materialization](#algorithm-and-materialization) | contractions, reductions, fused pipelines |
| How should tiles be ordered and assigned? | [Tile scheduling and persistence](#tile-scheduling-and-persistence) | attention, convolution, multi-CTA matmul, MoE |
| Which tile and resource knobs matter? | [Tiles, instructions, and resources](#tiles-instructions-and-resources) | convolution, multi-CTA matmul, block-scaled matmul |
| How should data reach the compute pipe? | [Data movement and locality](#data-movement-and-locality) | convolution, block-scaled matmul, MoE |
| When should work be pipelined or warp-specialized? | [Pipelines and warp specialization](#pipelines-and-warp-specialization) | all compute-heavy examples |
| When can multiple CTAs help? | [Multi-CTA cooperation](#multi-cta-cooperation) | attention, multi-CTA matmul, block-scaled matmul, MoE |
| How should a search be constructed? | [Autotuning workflow](#autotuning-workflow) | convolution and matmul families |
| Which example is closest to my kernel? | [Example playbook](#example-playbook) | all nine example modules |

## Measure the bottleneck

Start from a correct implementation and keep the workload, output semantics, cache policy, and timing method unchanged while comparing versions.

### Report latency and an operation-appropriate rate

- Bandwidth-bound kernels: report effective GB/s or TB/s from explicitly counted bytes.
- Dense GEMM-like kernels: report `2 * M * N * K / time`.
- Convolution: derive output geometry before counting `2 * N * OH * OW * Co * Ci * R * S`.
- Causal attention: count only the triangular work when comparing effective TFLOP/s.
- Ragged MoE: count active tokens and active expert slices rather than dense capacity. Report both TFLOP/s and traffic rate when either compute or weight movement can dominate.

Always include latency. A rate without the work formula hides whether padding, masking, split-K reduction, routing, or fused epilogues were counted.

### Compare against the relevant machine limit

Use `nvidia-smi` or `rocm-smi` to identify the device and its clocks/power state, then obtain the architecture's peak memory bandwidth and arithmetic throughput. Compare achieved rates with the limit that matches the kernel's dtype and instruction path.

The MoE example prints both achieved TFLOP/s and TB/s against explicit peaks. Keep that format, but replace its hard-coded peaks with bounds for the actual machine.

Use `max(useful_flops / compute_peak, compulsory_bytes / bandwidth_peak)` as an optimistic floor, with consistent units and the correct dense/sparse instruction precision. Keep three byte models distinct: compulsory logical traffic, configuration-specific requests including reloads/padding, and measured physical traffic at a named cache/memory level. Repeated requests may hit cache; request TB/s is not DRAM TB/s.

Include padded/executed FLOPs, serial tiles per CTA, physical CTA/cluster counts, residency limits, and partial-wave fill when ranking configurations. Calibrate against measurements and retain several plausible families. A model identifying a bandwidth floor does not establish that measured execution saturates HBM; low eligibility, dependency chains, or epilogue issue throughput may dominate. Validate model rankings on held-out workloads rather than reporting training fit as predictive accuracy.

### Control the timing boundary

- Allocate tensors, descriptors, workspaces, and routing metadata outside the timed region unless production execution rebuilds them every call.
- Warm up compilation and lazy initialization before sampling.
- CUDA-graph timing is appropriate for short, repeated launches only when graph capture matches production semantics.
- Cache behavior is part of the experiment. The attention example avoids a graph helper when it needs L2 clearing; the multi-CTA matmul example explicitly clears L2 between profiled repetitions.
- Validate the selected kernel before profiling. Profiler counters explain a timing result; they do not establish improvement.

Use Proton first for latency plus effective GB/s or TFLOP/s under the requested boundary. Detailed counters or [partition instrumentation](proton-instrumentation.md) may diagnose a baseline, regression, or winner when needed; neither is a mandatory stage. See [measurement contracts](profiling-benchmarking-autotuning.md#1-establish-the-measurement-contract) before comparing isolated and complete pipelines.

## Algorithm and materialization

Write the computation with shapes and named free/reduction axes before changing it. For batched GEMM `A[B,M,K] @ X[B,K,N]`, a plain output-N sum can move to `A @ X.sum(N)`; an intervening coefficient `C[B,M,N]` generally prevents reducing bare X. Another contraction order may be legal, but preserve shared indices, nonlinear operations, masks, and finite-precision casts.

Compare full materialization, tiled/resident intermediates, recomputation, and valid reassociation by total work and traffic across all consumers. A smaller workspace is not necessarily faster: bounded panels still write/read the full matrix over time, may multiply launches, and are not guaranteed to remain cached. Moving a partial reduction into a producer can make that producer's epilogue the new bottleneck while duplicating metadata reads.

Saving a forward intermediate is an API-level alternative only when that API is in scope. Never cache input-dependent results across calls as an optimization. Narrower scratch is a separate precision decision, not automatically legal because outputs are low precision; use [the numerical contract](correctness-checks.md#define-the-numerical-contract).

Consider a scalar/vector tail or rank-one update when a nearly empty final MMA tile wastes substantial work. Charge indexing, branching, and changed live ranges against the avoided padded compute. Test the real tail distribution rather than generalizing a single-tail win.

## Tile scheduling and persistence

### Use a non-persistent grid as the baseline

A non-persistent grid lets hardware schedule one program per logical tile. It is simplest and often sufficient when there are many uniform tiles and little prologue or epilogue overhead.

### Use persistence to amortize per-tile overhead

A simple starting grid for a persistent family is:

```python
logical_tiles = triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N)
grid = (max(1, min(logical_tiles, sm_count // num_ctas)),)
```

Try persistence for matmul-like kernels when tile-level prologue, epilogue, descriptor setup, or scheduler latency is material. It is especially useful when a worker can advance directly to another tile while its partitions retain pipeline state.

Do not use persistence merely because the kernel is a matmul. It can lose hardware load balancing and may reduce cache locality with a poor tile order. The grid above is not a residency law: tune workers against actual cluster placement, resources, load balance, and permitted concurrent work. Keep counts device-relative instead of baking in the development GPU's SM count.

### Tune tile order for reuse and balance

The examples use several reusable orders:

- Grouped attention order keeps nearby heads or sequence tiles together; causal mode uses a different group size because work varies across the triangular domain.
- Planar snake order alternates traversal direction inside a band. Tune the minor dimension and band width (`GRID_MINOR_DIM`, `GRID_TILE_WIDTH`) to improve operand reuse without creating a long tail.
- MoE banded row-major order (`BAND_N`) visits a bounded range of output-N tiles for each ragged M region, trading weight locality against load balance.
- Convolution persistent schedulers assign contiguous ranges of logical tiles to resident programs.

Tile-order knobs are workload-shape knobs. Include them in a search only when they can change reuse or imbalance. Derive the traversal from physical strides and operand reuse, not tensor-axis names. Group only tasks sharing the same physical operand; crossing a reuse-group boundary can add reloads and uneven tails.

Increasing group size trades fewer operand requests for longer CTA lifetimes and less independent work. More CTAs is also not an objective by itself: splitting output tiles may duplicate inputs, and splitting a reduction adds partials and a merge. Try a legal alternate GEMM orientation when an instruction's minimum M tile blocks a useful output split, but account for its new layout and traffic.

### Choose static scheduling or dynamic CLC deliberately

The block-scaled matmul examples provide two persistent schedulers:

- A static persistent scheduler advances by `num_programs` and has low overhead.
- Cluster Launch Control (CLC) requests canceled tiles dynamically and can recover work when runtime imbalance is significant.

Issue or prefetch the next scheduling request early enough to overlap its latency. In the block-scaled example, the fixed policy uses static scheduling for shorter K and CLC for longer K; treat that threshold as a starting hypothesis, not a portable rule.

### Use split-K only when extra parallelism repays reduction

The dgrad and wgrad examples expand the logical tile space by an active split-K factor, write deterministic FP32 partials, and launch a separate reduction.

- Compute the active split count from actual K iterations; a requested factor may collapse to fewer useful splits.
- Add split-K when M/N tile count underfills the device or a long reduction leaves insufficient parallel work.
- Charge workspace allocation, partial writes, and the reduction kernel to end-to-end latency.
- Bound workspace size and indexing range before launching.
- Keep split-K output handling out of the ordinary direct-store path so correctness and timing are unambiguous.

## Tiles, instructions, and resources

### Define the physical tile before tuning its dimensions

For each candidate, record:

- logical output tile and reduction tile;
- per-CTA tile after cluster sharding;
- operand element types and packed-element factors;
- MMA instruction shape and operand orientation;
- register, shared-memory, and tensor-memory ownership;
- epilogue subtile shape;
- expected live buffer counts and target residency.

`BLOCK_M=256` does not mean the same thing in a 1CTA kernel and a 2CTA kernel. The multi-CTA examples derive descriptor shapes and tensor-memory layouts from the per-CTA ownership.

### Tune interacting resource knobs together

The examples expose these recurring choices:

| Knob | Primary effect | Main risk |
| --- | --- | --- |
| `BLOCK_M`, `BLOCK_N` | reuse, instruction count, number of logical tiles | tails, register/TMEM footprint, reduced parallelism |
| `BLOCK_K` | work per load stage and MMA issue efficiency | shared-memory use and longer pipeline latency |
| `num_warps` | lane/warp ownership and issue throughput | register pressure and incompatible layouts |
| `num_ctas` / CGA layout | operand sharing and cluster tile size | synchronization cost and lower cluster residency |
| input buffer depth | hides global-memory latency | shared-memory growth |
| accumulator depth | overlaps MMA and epilogue | TMEM/register growth |
| epilogue subtile width | earlier stores and lower temporary footprint | more store/barrier overhead |
| partition register limits | protects occupancy and balances roles | spills or throttled critical partitions |

Retune tile shape after adding stages, accumulator buffering, warp specialization, or multi-CTA cooperation. Those changes alter the feasible resource envelope. Distinguish requested register caps, actual allocation, and per-partition budgets. Lower caps can introduce spills; higher caps can remove them or exceed launch limits. A few extra spills can still accompany a net overlap win, so resource counts are evidence, not acceptance criteria.

### Runtime loops versus unrolling

Use runtime loops for repeated work when API constraints permit, and compare with static unrolling when it enables meaningful constant folding or scheduling. Small descriptor/barrier initialization loops and constant-origin slices may require compile-time indices. Do not replace them blindly.

Inspect executable size, loop control, live ranges, spills, and actual latency. A smaller binary alone is not a win. Kernel factories/closures must produce distinct specialization identities for distinct bodies; verify generated code rather than assuming a source-level loop change reached the executable.

### Reject invalid combinations before timing

Examples prune candidates when:

- a CTA-sharded dimension exceeds a legal instruction or tensor-memory width;
- an epilogue split crosses ownership held by another warp or CTA;
- descriptor block shapes do not match the candidate tile;
- shared-memory or tensor-memory allocations exceed target capacity;
- a target-specific instruction requires an exact per-CTA tile shape;
- packed FP4/FP8 data or scale dimensions violate alignment and layout rules.

Prefer explicit predicates in the config generator. Catching compilation failures and assigning infinite cost is a fallback for constraints that cannot be predicted cheaply.

## Data movement and locality

### Balance coalescing, vectorization, and conversion

Choose register layouts so adjacent lanes efficiently cover the contiguous global-memory dimension. Coalescing across lanes and vector width within each lane are different properties. Inspect masks, row pitch, and emitted memory instructions; changing a vector knob does not prove vectorization.

Optimize layout cost across loads, MMA/TMEM, reduction, and stores. A `gl.convert_layout` may become shuffles or a shared exchange, yet still be cheaper than making every consumer use the instruction-mandated layout. Test direct loads only into legal layouts and compare the complete epilogue. Retaining values avoids reloads but extends register lifetimes; inspect whether the compiler actually eliminated loads or introduced spills.

For ragged rows, an aligned body plus masked scalar tail can recover vector operations without shifting/gathering entire rows. Prove bounds for all widened reads and never read unwritten scratch padding. Wider containing-word loads can retain the same instruction count while adding extraction work; register gathers may cost more than scalar loads.

Auxiliary data is real traffic. The block-scaled tutorial and examples pack scale tensors so short K-contiguous fragments become fuller memory transactions, then unswizzle in shared or tensor memory. The MoE example similarly accounts for routing, gather indices, scales, and active expert weights.

See [layouts and tiled indexing](api-usage-reference.md#layouts-and-tiled-indexing) and [block-scaled MMA](api-usage-reference.md#block-scaled-mma) for the corresponding API patterns.

### Use TMA when descriptors remove meaningful address work

TMA is most useful when a regular tile can be described once and transferred repeatedly. It reduces address/mask register pressure and composes with shared-memory pipelines.

The convolution examples show two host-side prerequisites:

- pad channel dimensions when TMA-visible outer strides would otherwise violate 16-byte alignment;
- materialize a compatible contiguous tensor when an existing outer stride is misaligned.

Descriptor construction or mutation must match the candidate tile. Matmul and fprop use autotune pre-hooks; dgrad and wgrad construct descriptors from the selected metadata before timing.

Check alignment per operand, including non-innermost byte strides. One ragged tensor does not make every operand ineligible for TMA. Charge padding, packing, encoding, decoding, and output-layout restoration to the complete path; faster aligned consumers can lose after preprocessing. Zero-fill guarantees must come from the actual transfer/masking semantics.

TMA stores also need shared staging, proxy ordering, safe source-buffer lifetime, and a final drain. Reusing dead shared storage avoids allocation but not that work. Compare direct stores, immediate-wait TMA stores, and appropriately pipelined stores rather than assuming async is faster.

### Cache hints and inline assembly

First verify that a knob changes generated instructions. Ordinary-load/store cache flags do not automatically control TMA or other asynchronous transfer policies. Identical normalized instructions/resources are a no-op control even if binary hashes differ. Where code changes, isolate cache policy from register allocation and scheduling before attributing a gain.

Prefer supported native packed/vector operations when they emit the required arithmetic. Use inline assembly for a demonstrated code-generation gap, not as a default optimization tier. Check operand constraints, precision, instruction mix, and block-uniform semantics; compare with a native control at the same geometry. Assembly can change scheduling without exposing a unique hardware capability.

### Treat multicast as a reuse optimization

Multi-CTA attention, block-scaled matmul, and MoE selectively multicast operands or scales. Multicast helps only when CTAs consume the same data and the saved traffic exceeds cluster coordination cost.

Use distinct CGA layouts for operands whose broadcast dimensions differ. A common `num_ctas` value does not imply identical descriptor sharding.

### Fuse only work that removes material traffic or launch overhead

The MoE kernel fuses ragged gather, scaled matmul, bias, SwiGLU, and output scaling. The benefit comes from avoiding intermediate tensors and additional launches, but the fusion also creates separate activation-load, weight-load, MMA, and epilogue pressure.

When adding a fused operation, measure end-to-end bytes and latency, then rebalance buffer counts, register budgets, and epilogue subtiles. Do not judge the fusion only by the inner MMA rate.

Map ownership of every final output before deciding fusion is impossible or profitable. Independent output tiles may be co-assigned without identical reduction domains, but any partial outputs need a legal merge. A heterogeneous kernel can inherit the largest branch's resource footprint. Fusion may sacrifice useful parallelism or concurrency even while removing launches.

When permitted, compare fusion with separate serial kernels, multiple streams, or programmatic dependent launch (PDL) on supported targets. Include caller-stream dependencies and completion joins; PDL release/wait points must respect real data dependencies and are not a promise of concurrent scheduling. Co-tune these policies with kernel resources and measure complete GPU spans. Fewer producer workers can leave SMs for another branch even when its CTAs cannot co-reside with the producer. Slower individual kernels may still yield a shorter complete span.

## Pipelines and warp specialization

### Add pipeline depth only to hide a measured latency

A correct ring needs empty/ready barriers, buffer index, and phase state. Tune depth after identifying the slow path:

- more input buffers can hide global/TMA latency;
- more accumulator buffers can overlap MMA with the epilogue;
- epilogue shared-memory subtiles can overlap tensor-memory drain with stores.

Stop increasing depth when latency plateaus, shared memory lowers residency, or extra live state raises register pressure. The examples commonly search input depths around 2–6, but those values are not bounds or defaults.

Trace the main loop, not just the epilogue: issuing async MMA followed immediately by a completion wait can serialize every tile despite a stage-count knob. Defer waits only until the dependent use or safe buffer reuse. Check that the installed Gluon loop API actually provides the intended pipelining; an ordinary runtime loop is not proof of automatic software pipelining.

Half-tile register prefetch can hide latency without another full shared slot. Epilogue subtiles can shorten live ranges, but also add control/conversion work or delay accumulator release. Keep one full-size control and tune tile geometry, prefetch distance, and register budgets jointly.

### Give partitions distinct jobs and budgets

Compute-heavy examples split work into load, MMA, epilogue, and sometimes scheduler partitions. The MoE and attention examples go further by assigning different warp counts and register budgets to roles.

Tune partition resources from the critical path:

- add load warps when descriptor/gather issue throughput starves MMA;
- add epilogue warps or change its 2D ownership when conversion, activation, or stores trail compute;
- protect MMA registers when accumulator or instruction feeding is constrained;
- reduce a noncritical partition's register allocation when occupancy is lost.

Warp specialization has synchronization and resource overhead, including compiler-generated register handoff. Keep a synchronous or simpler pipelined version as the comparison. A short kernel with abundant independent CTAs may not repay extra partitions. A heavier epilogue can benefit from dedicated warps even when the matrix operation is small.

Use [partition scopes and events](proton-instrumentation.md) when the limiting stage is unclear. High overlap does not rule out backpressure: an epilogue may govern accumulator reuse, causing MMA to wait and then blocking input loaders. Additional buffering hides latency only until steady-state throughput is limited by the slowest stage.

### Release lifetimes as soon as the consumer is done

`06-overlapping-accumulator.py` demonstrates a general lifetime optimization. Two accumulator windows overlap the tensor-memory columns used by scales. The epilogue drains the overlapping edge first, signals a dedicated barrier, and lets the next MMA use those columns before the entire previous accumulator is drained.

Apply this pattern only when all of the following are explicit:

- exact overlapping regions;
- which consumer releases each region;
- earliest safe release point;
- separate synchronization for partial-region reuse and full-buffer reuse;
- a correctness test for the storage plan itself.

This is not an invitation to alias live storage. It is a measured schedule transformation with a proof obligation.

Separate operand and metadata rings if their last consumers differ; a coupled empty barrier can unnecessarily retain input buffers until the epilogue finishes. Retune depths and workers after decoupling. Do not release a whole accumulator when only its first subtile has drained.

The same proof applies to global scratch/output aliasing. It may eliminate a separate allocation without removing intermediate write/read traffic. Preserve fresh output semantics and cross-CTA read-before-overwrite safety; see [correctness checks](correctness-checks.md#memory-and-synchronization-proof-obligations).

## Multi-CTA cooperation

Compare 1CTA and 2CTA implementations as separate strategy families.

Multi-CTA can win by increasing the cluster tile, broadcasting operands, sharing scale data, or using collaborative MMA. It can lose through cross-CTA barriers, distributed shared-memory traffic, fewer resident clusters, or poorly shaped per-CTA tiles.

The examples use these safeguards:

- derive `num_ctas` from the CGA layout and keep every register/shared/TMEM layout consistent;
- enforce legal per-CTA MMA shapes with static assertions or config predicates;
- derive persistent cluster workers from physical CTA count, cluster placement, and actual residency rather than treating logical workers as individual CTAs;
- define operand-specific broadcast layouts;
- restrict epilogue splitting when the split dimension is owned by another CTA;
- tune 1CTA and 2CTA pools independently, then compare their best valid results.

Do not infer that a 2CTA winner on a large square GEMM will win for short reductions, ragged batches, or small output grids. Separate multicast-only and collaborative-MMA controls where possible. Duplicated independent-CTA requests may already hit cache, so multicast need not save DRAM bytes.

Retune block shapes and pipeline protocols for each family. Inspect distributed stores, proxy fences, completion fan-in, and immediate per-iteration waits. A synchronous losing two-CTA implementation does not disqualify a pipelined implementation; conversely, lower shared usage helps only if residency or overlap can actually improve.

## Autotuning workflow

### 1. Identify the bottleneck and implementation family

Choose non-persistent versus persistent, ordinary versus split-K, static versus CLC, and 1CTA versus multi-CTA before creating a large cross-product. Search across families only when the timing boundary and correctness semantics are identical.

### 2. Generate constrained candidates

Search only knobs that can affect the identified bottleneck. A compact pattern from the matmul examples is:

```python
def get_configs(pre_hook):
    return [
        triton.Config(
            {
                "BLOCK_M": bm,
                "BLOCK_N": bn,
                "BLOCK_K": bk,
                "STAGES": stages,
                "CGA_LAYOUT": cga,
            },
            num_warps=4,
            num_ctas=2 ** len(cga),
            pre_hook=pre_hook,
        )
        for bm in (64, 128)
        for bn in (128, 256)
        for bk in (64, 128)
        for stages in (2, 4, 6)
        for cga in ((), ((1, 0),))
        if legal_per_cta_shape(bm, bn, cga)
        if fits_resources(bm, bn, bk, stages, cga)
    ]
```

The helper predicates are application-specific; implement them from instruction, layout, alignment, shared-memory, register, tensor-memory, and target constraints.

### 3. Update configuration-dependent descriptors

Use a pre-hook when a candidate changes TMA block shapes or layouts:

```python
kernel = triton.autotune(
    configs=get_configs(pre_hook=set_descriptor_blocks),
    key=["M", "N", "K"],
)(kernel_impl)
```

The hook should update descriptor block shapes and operand-specific CGA layouts consistently with compilation and launch. Exclude tuning-only setup from measurement, but include any descriptor updates or preprocessing required on each production call within the chosen measurement contract.

### 4. Key on effective workload geometry

- Dense matmul: M, N, K, plus dtype/packing when it changes instructions or traffic.
- Convolution: effective implicit-GEMM dimensions, output H/W, stride/padding class, and other values that can change tile count or descriptor behavior.
- Attention: sequence length, head dimension, dtype, causal mode, and target capability.
- Ragged MoE: expected slice-size class and routing distribution, not only dense matrix dimensions.

Do not add raw dimensions that map to identical launch geometry; they fragment the cache without changing the winner.

### 5. Time valid end-to-end candidates

Follow [the profiling workflow](profiling-benchmarking-autotuning.md#7-autotune-after-identifying-the-bottleneck): compile first, numerically screen, benchmark serially, and jointly confirm interacting stages. Include the actual production configuration, split-K reductions, preprocessing, and epilogues. Reset only state requiring initialization. Cache selections by effective workload and environment identity; preserve a supported baseline for debugging and CI.

### 6. Record and revalidate the winner

Record the full configuration, search coverage, source/compiler identity, measurement protocol, and rejected alternatives with retest conditions. Qualify and independently benchmark the deployed winner, holding out inputs and representative shapes when generalizing. A compiler, clock, precision-contract, or runtime-protocol change can invalidate a prior selection. Keep workload-specific policies in the project, not as general skill defaults.

## Example playbook

### `01-attention-forward.py`

Borrow: persistent grouped scheduling, role-specific shared/TMEM channels, buffer counts selected by head dimension and dtype, register-pressure controls for softmax/exp, optional 2CTA operand reuse, and cache-policy-aware benchmarking.

Retune: sequence length, causal mode, head dimension, dtype, KV buffer depth, softmax splitting, register cap, occupancy, and CGA layout. The file uses a hand-selected policy rather than a generic autotuner.

### `02-conv-common.py`

Borrow: TMA channel padding, stride repair, a phase-aware ring counter, and a simple persistent scheduler. These are support mechanisms used by all three convolution directions.

### `02-conv-fprop.py`

Borrow: implicit-GEMM mapping, persistent load/MMA/epilogue partitions, descriptor pre-hooks, effective-geometry autotune keys, and accumulator-depth constraints for large TMEM tiles.

Retune: M/N/K tiles, input buffer depth, accumulator depth, output geometry key, and TMA descriptor blocks.

### `02-conv-dgrad.py`

Borrow: decomposition into stride-dependent subproblems, host-side autotuning across the combined workload, active split-K, deterministic FP32 partial reduction, failure-safe candidate timing, and a cache keyed by complete effective geometry.

Retune: tile sizes, split-K, pipeline depth, and the balance between per-subproblem occupancy and total workspace/reduction cost.

### `02-conv-wgrad.py`

Borrow: persistent implicit GEMM over filter/channel tiles, split-K over the spatial reduction, TMA im2col, workspace safety checks, and host-side selection of the end-to-end configuration.

Retune: spatial split-K, Co/Ci tile sizes, buffer depth, and whether the extra reduction is profitable for the target shape.

### `03-matmul-multicta.py`

Borrow: constrained CTA-layout generation, planar-snake order, CLC prefetch, separate load/MMA/epilogue/scheduler partitions, descriptor pre-hooks, accumulator and epilogue staging, Proton profiling, and winning-config reporting.

Retune: block M/N/K, grid minor dimension and width, load stages, accumulator stages, epilogue subtile width, CGA layout, and 1CTA versus multi-CTA.

### `04-2cta-block-scale-matmul.py`

Borrow: packed scale layouts, scale unswizzling, target-specific instruction constraints, static and CLC persistent schedulers, separate 1CTA/2CTA autotuners, descriptor pre-hooks, and explicit best-config reporting.

Retune: data format, K tile, scale traffic, input/accumulator buffers, epilogue width, scheduler, grid order, and CTA count. Keep target-specific Blackwell/Rubin policies separate.

### `05-moe-bmm1-fused-gather.py`

Borrow: ragged block schedules, banded N traversal, fused gather/matmul/bias/SwiGLU, independent activation/weight pipelines, per-partition warp/register budgets, selective multicast, workload-class configuration policies, and dual TFLOP/s/TB/s reporting.

Retune: expected slice size and routing skew, band width, block M/N/K, CTA count, activation/weight/accumulator buffers, gather-index reuse, multicast, epilogue subtiles, occupancy, and register caps. Do not copy the many slice-size constants to a different model or GPU.

### `06-overlapping-accumulator.py`

Borrow: explicit tensor-memory storage planning, partial-lifetime release, ping-pong accumulator windows, overlap-first epilogue traversal, and separate barriers for partial and full reuse.

Retune: only after confirming tensor-memory capacity is the blocker and epilogue drain delays MMA. Compare overlap enabled and disabled with identical fixed geometry.

## Tutorial source map

- [Autotuning](api-usage-reference.md#autotuning-pattern): basic search and bandwidth measurement.
- [Layouts](api-usage-reference.md#layouts-and-tiled-indexing): coalescing, vectorization, register ownership, and conversion cost.
- [Async copy](api-usage-reference.md#shared-memory-and-async-copy) and [TMA](api-usage-reference.md#tma-and-mbarriers): buffer-depth, bank-layout, descriptor, alignment, and proxy-fence tradeoffs.
- [Hopper WGMMA](api-usage-reference.md#hopper-wgmma) and [Blackwell tcgen05](api-usage-reference.md#blackwell-tensor-memory-and-tcgen05): instruction shape, resource pruning, operand placement, and pipeline retuning.
- [Persistence](api-usage-reference.md#persistent-kernels), [warp specialization](api-usage-reference.md#warp-specialization), and [CLC](api-usage-reference.md#cluster-launch-control): scheduling, partitioning, and overlap.
- [Gather/scatter](api-usage-reference.md#blackwell-tma-gather-and-scatter), [tensor-memory copy](api-usage-reference.md#tensor-memory-copy), [block-scaled MMA](api-usage-reference.md#block-scaled-mma), [im2col](api-usage-reference.md#tma-im2col), and [multi-CTA](api-usage-reference.md#multi-cta-layouts-and-launch): specialized data movement and cooperation.

For measurement mechanics and profiler commands, use [profiling-benchmarking-autotuning.md](profiling-benchmarking-autotuning.md). For API syntax, use [api-usage-reference.md](api-usage-reference.md).
