# 03 — Parallel Sum Reduction (`out = sum(x)`)

## Goal
Compute the scalar sum of an FP32 array of length `N` into a single float `*out`, progressing from naive shared-memory tree reduction to warp-shuffle vectorized reductions.

## Shapes & Memory Budget
- Edge tests: `N = 1, 7, 31, 32, 33, 255, 256, 100003`
- Benchmark: `N = 33,554,432` FP32 (`128 MiB` read >> 2 MiB L2)
- Primary metric: Effective read GB/s (% of `176.03 GB/s`)

## Optimization Ladder (`--version`)
- **v0**: Interleaved addressing in shared memory + `atomicAdd` per block (warp divergence + bank conflicts)
- **v1**: Sequential addressing in shared memory (conflict-free)
- **v2**: Warp-level reduction via `__shfl_down_sync` (only 1 SMEM write per warp, minimal `__syncthreads()`)
- **v3**: `float4` vectorized grid-stride register accumulation before warp/block reduction

## Commands
```bash
make run P=03_reduce_sum ARGS="--version 0"
make run P=03_reduce_sum ARGS="--all-versions"
```
