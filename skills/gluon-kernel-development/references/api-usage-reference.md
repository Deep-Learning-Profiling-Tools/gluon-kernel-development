# Gluon API and Example Reference

This is a compact, self-contained reference distilled from the 14 Gluon tutorials at Triton commit `bfa6b3888c1dddc339f69b2ad8bada9bb9e4b135` (2026-08-27). It keeps representative API patterns and constraints instead of reproducing every tutorial, comment, test, and benchmark.

Gluon is experimental. If a supplied repository or installed package disagrees with this snapshot, use the concrete local API and state the adaptation. Advanced snippets below show the essential call sequence; they are not all standalone programs.

## Find a pattern

| Task | Section | Tutorial source |
| --- | --- | --- |
| Kernel, launcher, `gl.constexpr` | [Minimal kernel and launch](#minimal-kernel-and-launch) | 01 |
| Register layouts, indexing, conversion | [Layouts and tiled indexing](#layouts-and-tiled-indexing) | 02 |
| Shared memory and Ampere async copy | [Shared memory and async copy](#shared-memory-and-async-copy) | 03 |
| Hopper/Blackwell TMA and mbarriers | [TMA and mbarriers](#tma-and-mbarriers) | 04 |
| Hopper WGMMA | [Hopper WGMMA](#hopper-wgmma) | 05 |
| Blackwell tensor memory and MMA | [Blackwell tensor memory and tcgen05](#blackwell-tensor-memory-and-tcgen05) | 06, 10, 11 |
| Persistent scheduling | [Persistent kernels](#persistent-kernels) | 07 |
| Warp specialization | [Warp specialization](#warp-specialization) | 08 |
| Gather/scatter, CLC, im2col, multi-CTA | [Specialized operations](#specialized-operations) | 09, 12, 13, 14 |
| Autotuning | [Autotuning pattern](#autotuning-pattern) | 01 |

## Minimal kernel and launch

Common imports:

```python
import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
```

A complete masked vector-copy pattern:

```python
@gluon.jit
def vector_copy_kernel(src, dst, n, BLOCK: gl.constexpr, layout: gl.constexpr):
    offsets = gl.program_id(0) * BLOCK + gl.arange(0, BLOCK, layout=layout)
    mask = offsets < n
    values = gl.load(src + offsets, mask=mask)
    gl.store(dst + offsets, values, mask=mask)


def vector_copy(src, dst, BLOCK=256, num_warps=4):
    layout = gl.BlockedLayout([1], [32], [num_warps], [0])
    grid = (triton.cdiv(src.numel(), BLOCK),)
    return vector_copy_kernel[grid](
        src, dst, src.numel(), BLOCK, layout, num_warps=num_warps
    )
```

Use `gl.constexpr` for tile sizes, layouts, instruction choices, buffer counts, and other compile-time branches. A grid may be a tuple or a function of autotuning metadata. Pass `num_warps` and `num_ctas` at launch, and keep them consistent with the layouts constructed for the kernel.

Useful program queries include:

```python
pid_m = gl.program_id(0)
pid_n = gl.program_id(1)
grid_m = gl.num_programs(0)
warps = gl.num_warps()
ctas = gl.num_ctas()
```

## Layouts and tiled indexing

### Register layouts

`BlockedLayout` distributes elements through registers, lanes, warps, and optionally CTAs:

```python
layout_1d = gl.BlockedLayout(
    size_per_thread=[1],
    threads_per_warp=[32],
    warps_per_cta=[4],
    order=[0],
)

layout_2d = gl.BlockedLayout(
    size_per_thread=[1, 1],
    threads_per_warp=[1, 32],
    warps_per_cta=[1, 4],
    order=[1, 0],
)
```

Create one-dimensional indices with `SliceLayout`, then broadcast them into a tile:

```python
rows = row_start + gl.arange(0, BLOCK_M, gl.SliceLayout(dim=1, parent=layout_2d))
cols = col_start + gl.arange(0, BLOCK_N, gl.SliceLayout(dim=0, parent=layout_2d))
offsets = rows[:, None] * row_stride + cols[None, :] * col_stride
mask = (rows[:, None] < M) & (cols[None, :] < N)
tile = gl.load(ptr + offsets, mask=mask)
```

The `order` and lane/warp decomposition should make the contiguous global-memory dimension contiguous across lanes. Layouts propagate through ordinary tensor operations; introduce them where indices or tiles are created.

### Layout conversion

Use a conversion only when producer and consumer layouts cannot be made compatible:

```python
value_in = gl.load(src + offsets_in, mask=mask_in)
value_out = gl.convert_layout(value_in, output_layout)
gl.store(dst + offsets_out, value_out, mask=mask_out)
```

Conversions across warps may require shared memory. Prefer a single end-to-end layout when it keeps both memory access and downstream instruction layouts efficient.

### Shared-memory layouts and descriptors

Use a generic swizzled layout for ordinary shared-memory staging:

```python
smem_layout: gl.constexpr = gl.SwizzledSharedLayout(
    vec=1, per_phase=1, max_phase=1, order=[1, 0]
)
smem = gl.allocate_shared_memory(dtype, [NUM_BUFFERS, BLOCK_M, BLOCK_N], smem_layout)
buffer = smem.index(buffer_index)
buffer.store(register_tile)
register_tile = buffer.load(register_layout)
```

TMA and matrix instructions normally require `NVMMASharedLayout`:

```python
smem_layout = gl.NVMMASharedLayout.get_default_for(block_shape, gl.float16)
smem = gl.allocate_shared_memory(gl.float16, block_shape, smem_layout)
transposed_view = smem.permute((1, 0))
```

## Shared memory and async copy

Ampere async copy moves global memory directly into shared memory. Commit issued copies as a group and wait before reading the destination:

```python
from triton.experimental.gluon.language.nvidia.ampere import async_copy as cp


@gluon.jit
def async_copy_tile(src, dst, n, BLOCK: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [4], [0])
    offsets = gl.program_id(0) * BLOCK + gl.arange(0, BLOCK, layout)
    mask = offsets < n
    smem_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    smem = gl.allocate_shared_memory(src.dtype.element_ty, [BLOCK], smem_layout)

    cp.async_load(smem, src + offsets, mask=mask)
    cp.commit_group()
    cp.wait_group(0)

    gl.store(dst + offsets, smem.load(layout), mask=mask)
```

For a pipeline, allocate `[num_buffers, ...]`, rotate buffers with `.index(i % num_buffers)`, prefill `num_buffers - 1` groups, use `cp.wait_group(num_buffers - 1)` in steady state, and drain with decreasing wait counts. Do not overwrite a buffer until its consumer has finished.

## TMA and mbarriers

Hopper and newer use tensor descriptors plus shared-memory barriers:

```python
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
from triton.experimental.gluon.language.nvidia.hopper import (
    fence_async_shared,
    mbarrier,
    tma,
)
```

Create descriptors on the host:

```python
block_shape = [BLOCK_M, BLOCK_N]
layout = gl.NVMMASharedLayout.get_default_for(block_shape, gl.float16)
src_desc = TensorDescriptor.from_tensor(src, block_shape, layout)
dst_desc = TensorDescriptor.from_tensor(dst, block_shape, layout)
```

Load and store one tile:

```python
@gluon.jit
def tma_copy_kernel(src_desc, dst_desc):
    smem = gl.allocate_shared_memory(
        src_desc.dtype, src_desc.block_type.shape, src_desc.layout
    )
    bar = mbarrier.allocate_mbarrier()
    mbarrier.init(bar, count=1)
    mbarrier.expect(bar, src_desc.block_type.nbytes)
    tma.async_load(src_desc, [0, 0], bar, smem)
    mbarrier.wait(bar, phase=0, deps=[smem])
    mbarrier.invalidate(bar)

    tma.async_store(dst_desc, [0, 0], smem)
    tma.store_wait(pendings=0)
```

Barrier phases alternate when a barrier is reused. Initialize before first use, call `expect` with the bytes tracked for that phase, wait on the matching phase, and invalidate before the storage is reused for another purpose.

Use `fence_async_shared()` between a generic shared-memory write and a TMA/MMA read through the async proxy:

```python
smem.store(value)
fence_async_shared()
tma.async_store(desc, coords, smem)
```

`tma.store_wait(pendings=0)` normally permits shared-memory reuse after TMA has read the source. Use `read_only=False` when another CTA or kernel must observe the global-memory write before publication.

## Hopper WGMMA

Import the Hopper helpers:

```python
from triton.experimental.gluon.language.nvidia.hopper import (
    fence_async_shared,
    warpgroup_mma,
    warpgroup_mma_wait,
)
```

The accumulator uses `NVMMADistributedLayout`. The right operand is in `NVMMASharedLayout`; the left operand may remain in shared memory or use a `DotOperandLayout` when already needed in registers:

```python
mma_layout: gl.constexpr = gl.NVMMADistributedLayout(
    version=[3, 0],
    warps_per_cta=[num_warps, 1],
    instr_shape=[16, INSTR_N, 256 // dtype.primitive_bitwidth],
)
acc = gl.zeros((BLOCK_M, BLOCK_N), dtype=gl.float32, layout=mma_layout)

lhs_reg_layout: gl.constexpr = gl.DotOperandLayout(
    operand_index=0,
    parent=mma_layout,
    k_width=32 // dtype.primitive_bitwidth,
)
lhs = lhs_smem.load(lhs_reg_layout) if LHS_IN_REG else lhs_smem

acc = warpgroup_mma(lhs, rhs_smem, acc, is_async=True, use_acc=use_acc)
acc = warpgroup_mma_wait(num_outstanding=0, deps=(acc,))
```

WGMMA uses warp groups, so use at least four warps and choose `warps_per_cta` and instruction shape together. Thread the returned accumulator through `warpgroup_mma_wait`; do not use the pre-wait value.

## Blackwell tensor memory and tcgen05

Core imports:

```python
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout,
    allocate_tensor_memory,
    tcgen05_commit,
    tcgen05_mma,
)
```

Allocate tensor memory and use its required register layout:

```python
tmem_layout: gl.constexpr = TensorMemoryLayout(
    block=(BLOCK_M, BLOCK_N),
    col_stride=1,
)
acc_tmem = allocate_tensor_memory(
    element_ty=gl.float32,
    shape=[BLOCK_M, BLOCK_N],
    layout=tmem_layout,
)

reg_layout: gl.constexpr = acc_tmem.get_reg_layout()
acc_tmem.store(gl.convert_layout(initial_acc, reg_layout))
acc = acc_tmem.load()
```

Issue and wait for fifth-generation MMA:

```python
mma_bar = mbarrier.allocate_mbarrier()
mbarrier.init(mma_bar, count=1)

tcgen05_mma(lhs_smem, rhs_smem, acc_tmem, use_acc=False)
tcgen05_commit(mma_bar)
mbarrier.wait(mma_bar, phase=0)
mbarrier.invalidate(mma_bar)

result = acc_tmem.load()
```

The accumulator is in tensor memory; the right operand is in shared memory, and the left operand may be in shared or tensor memory. Use a separate barrier from a TMA load barrier. A generic shared-memory write consumed by tcgen05 requires `fence_async_shared()` before the MMA.

### Tensor-memory copy

`tcgen05_copy` moves shared memory to tensor memory on the tensor pipe:

```python
from triton.experimental.gluon.language.nvidia.blackwell import tcgen05_copy

smem.store(value)
fence_async_shared()
tcgen05_copy(smem, tmem)
tcgen05_commit(bar)
mbarrier.wait(bar, phase=0)
value = tmem.load()
```

The shared and tensor-memory layouts must match a supported copy shape. The tutorial's common path uses a swizzled `NVMMASharedLayout` and `TensorMemoryLayout`; validate the exact dtype and block restrictions for the installed version.

### Block-scaled MMA

Scales use `TensorMemoryScalesLayout` and must match the logical K vector size:

```python
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryScalesLayout,
    tcgen05_mma_scaled,
)

scale_layout: gl.constexpr = TensorMemoryScalesLayout()
a_scale_tmem = allocate_tensor_memory(scale_dtype, [BLOCK_M, BLOCK_K // VEC_SIZE], scale_layout)
b_scale_tmem = allocate_tensor_memory(scale_dtype, [BLOCK_N, BLOCK_K // VEC_SIZE], scale_layout)

a_scale_tmem.store(gl.convert_layout(a_scale, a_scale_tmem.get_reg_layout()))
b_scale_tmem.store(gl.convert_layout(b_scale, b_scale_tmem.get_reg_layout()))
tcgen05_mma_scaled(
    a_smem,
    b_smem.permute((1, 0)),
    acc_tmem,
    a_scale_tmem,
    b_scale_tmem,
    a_format,
    b_format,
    use_acc=use_acc,
)
```

For packed fp4 operands, descriptor offsets and block shapes count storage bytes while `BLOCK_K` often counts logical elements. Keep that conversion explicit.

## Persistent kernels

Persistence assigns multiple output tiles to each launched program. A reusable scheduler can be a Gluon aggregate:

```python
@gluon.aggregate
class PersistentTileScheduler:
    begin: gl.tensor
    end: gl.tensor
    tiles_m: gl.tensor

    @gluon.jit
    def initialize(M, N, BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr):
        worker = gl.program_id(0)
        workers = gl.num_programs(0)
        tiles_m = gl.cdiv(M, BLOCK_M)
        total = tiles_m * gl.cdiv(N, BLOCK_N)
        count = gl.cdiv(total, workers)
        begin = worker * count
        return PersistentTileScheduler(begin, min(begin + count, total), tiles_m)

    @gluon.jit
    def get_tile(self, index):
        tile = self.begin + index
        return tile % self.tiles_m, tile // self.tiles_m
```

Allocate reusable barriers and MMA state outside the tile loop. Scope per-tile buffers inside the loop when their lifetimes should not overlap. Persistence trades hardware scheduling for explicit scheduling and reuse; compare against the non-persistent kernel.

## Warp specialization

Define partition functions with `@gluon.jit`, allocate shared communication buffers and barriers before specialization, then assign warp counts and register budgets:

```python
@gluon.jit
def load_partition(args):
    ...


@gluon.jit
def compute_partition(args):
    ...


@gluon.jit
def store_partition(args):
    ...


gl.warp_specialize(
    [
        (compute_partition, (compute_args,)),
        (load_partition, (load_args,)),
        (store_partition, (store_args,)),
    ],
    [1, 1],       # worker warp groups
    [24, 24],     # worker register budgets
)
```

On NVIDIA, warp and register allocation is warp-group based. Include worker warps in the launch/resource budget and pass an intentional `maxnreg` when required. Use `@gluon.aggregate` for structured partition arguments that contain tensors, descriptors, barriers, or compile-time fields.

## Specialized operations

### Blackwell TMA gather and scatter

For row-indexed access, the tensor descriptor block shape is `[1, BLOCK_Y]`, while the shared-memory destination/source is `[BLOCK_X, BLOCK_Y]`:

```python
tma.async_gather(desc, row_offsets, y_offset, barrier=bar, result=smem)
mbarrier.wait(bar, phase=phase, deps=[smem])

smem.store(values)
fence_async_shared()
tma.async_scatter(desc, row_offsets, y_offset, smem)
tma.store_wait(0)
```

The row-offset tensor requires the layout accepted by gather/scatter. The column offset must satisfy the instruction's 16-byte alignment. Negative offsets are supported by gather as zero-fill, but negative row or column offsets for scatter can produce an illegal instruction.

### Cluster Launch Control

Issue cancellation early and consume it after useful work:

```python
from triton.experimental.gluon.language.nvidia.blackwell import clc

result = gl.allocate_shared_memory(gl.int64, [2], gl.SwizzledSharedLayout(1, 1, 1, [0]))
bar = mbarrier.allocate_mbarrier()
mbarrier.init(bar, count=1)

clc.try_cancel(result, bar)
mbarrier.expect(bar, 16)
# perform the current tile
mbarrier.wait(bar, phase)
next_tile = clc.load_result(result)
has_work = next_tile.is_canceled()
tile_id = next_tile.program_id(0)
```

### TMA im2col

Configure the descriptor on the host and provide base coordinates plus spatial offsets in the kernel:

```python
from triton.experimental.gluon.nvidia.hopper import TensorDescriptorIm2Col

upper_h = (out_h - 1) * stride_h + 1 - H - pad_h
upper_w = (out_w - 1) * stride_w + 1 - W - pad_w
input_desc = TensorDescriptorIm2Col.from_tensor(
    input_nhwc,
    block_shape=[BLOCK_M, BLOCK_K],
    layout=input_layout,
    padding="zero",
    element_strides=[1, stride_h, stride_w, 1],
    pixel_box_lower_corner=[-pad_h, -pad_w],
    pixel_box_upper_corner=[upper_h, upper_w],
)

tma.async_load_im2col(
    input_desc,
    [batch, out_y * stride_h - pad_h, out_x * stride_w - pad_w, channel],
    [filter_y, filter_x],
    bar,
    input_smem,
)
```

TMA performs address generation and zero-fills out-of-bounds pixels/channels. Match descriptor geometry to the NHWC convolution contract.

### Multi-CTA layouts and launch

Shard a layout across CTAs with `cga_layout`, then launch with matching `num_ctas`:

```python
cga_layout: gl.constexpr = ((1,), (2,), (4,), (8,))[:gl.num_ctas().bit_length() - 1]
layout: gl.constexpr = gl.BlockedLayout(
    [4], [32], [gl.num_warps()], [0], cga_layout=cga_layout
)

multi_cta_kernel[grid](..., num_warps=4, num_ctas=4)
```

Reductions and layout conversions whose layouts shard the CTA dimension differently insert cross-CTA synchronization. Other TMA/MMA/barrier protocols remain the kernel author's responsibility.

For 2-CTA tcgen05, set `two_ctas=True` on the accumulator `TensorMemoryLayout` and on barriers that must collect both CTAs before MMA. For TMA multicast, give the destination a broadcast `cga_layout` and call `tma.async_load(..., multicast=True)`.

## Autotuning pattern

Gluon kernels use Triton's autotuner. Keep the grid dependent on metadata and keep launch parameters in `triton.Config`:

```python
@triton.autotune(
    configs=[
        triton.Config({"BLOCK": 256}, num_warps=4),
        triton.Config({"BLOCK": 512}, num_warps=8),
    ],
    key=["n"],
)
@gluon.jit
def tuned_copy_kernel(src, dst, n, BLOCK: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])
    offsets = gl.program_id(0) * BLOCK + gl.arange(0, BLOCK, layout)
    mask = offsets < n
    gl.store(dst + offsets, gl.load(src + offsets, mask=mask), mask=mask)


def tuned_copy(src, dst):
    def grid(meta):
        return (triton.cdiv(src.numel(), meta["BLOCK"]),)

    tuned_copy_kernel[grid](src, dst, src.numel())
```

Tune only valid, bottleneck-relevant choices. See [Profiling, benchmarking, and autotuning](profiling-benchmarking-autotuning.md) for search design and measurement rules.
