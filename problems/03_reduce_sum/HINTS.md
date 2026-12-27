# Hints — 03 Parallel Sum Reduction

## Level 1 — Reduction Hierarchy
- A full-device reduction has three levels: **thread-local accumulation** (registers) -> **warp reduction** (shuffles) -> **block reduction** (shared memory) -> **grid reduction** (`atomicAdd` or a 2nd kernel launch).
- Since the launcher receives a pre-zeroed `float* out` (or you can `cudaMemsetAsync(out, 0, sizeof(float))` before launching), launching a bounded number of blocks (e.g., `20 * 16 = 320` blocks) makes a single `atomicAdd(out, block_sum)` negligible (< 1 us).

## Level 2 — Warp Shuffle Pattern
- Avoid `__syncthreads()` inside the final warp! Instead, write a reusable helper:
  ```cpp
  __device__ __forceinline__ float warp_reduce_sum(float val) {
      for (int offset = 16; offset > 0; offset >>= 1)
          val += __shfl_down_sync(0xffffffff, val, offset);
      return val;
  }
  ```
- For a block of 256 threads (8 warps):
  1. Each warp reduces its register `val` via `warp_reduce_sum(val)`.
  2. Lane 0 of each warp writes `smem[warp_id] = val`.
  3. One `__syncthreads()`.
  4. Warp 0 loads `val = (lane < num_warps) ? smem[lane] : 0.0f` and calls `warp_reduce_sum(val)` once more.
  5. Thread 0 executes `atomicAdd(out, val)`.

## Level 3 — Vectorized `float4` Grid-Stride (`sm_86`)
- Have each thread accumulate as many `float4` elements as possible in a register (`float sum = 0.0f`) before doing a single warp/block reduction at the very end.
- Handle the `N % 4` tail elements cleanly with only the first few threads (`if (tid == 0 && blockIdx.x == 0)` or `idx < tail`).
- Note: Initialize `*out` to `0.0f` inside `launch_reduce_sum` via `cudaMemsetAsync(out, 0, sizeof(float))` so repeated benchmark calls do not accumulate into stale values!
