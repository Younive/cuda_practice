# Hints — 01 Elementwise Vector Addition

## Level 1 — Concept & Memory Access
- Global memory transactions happen in 32-byte sectors (128-byte cache lines). Adjacent threads in a warp (`threadIdx.x = 0..31`) must access adjacent addresses (`A[idx]`) for full coalescing.
- Each element reads 8 bytes (`A[i]`, `B[i]`) and writes 4 bytes (`C[i]`), so total traffic is `12 * N` bytes.

## Level 2 — Grid-Stride & Vectorization
- **v1 (Grid-stride)**: Launch `grid = min((N + 255) / 256, 20 * 16)` blocks (multiple waves across the 20 SMs) and loop `for (size_t i = idx; i < N; i += stride)`.
- **v2 (`float4`)**: Cast `A, B, C` to `const float4*` / `float4*` for `n4 = N / 4` elements. Process indices `[n4 * 4, N)` in a scalar tail loop (or separate tail check in thread 0 / last threads).
- Pointer alignment: `cudaMalloc` guarantees 256-byte alignment, so base pointers are always 16-byte aligned for `float4`.

## Level 3 — `sm_86` Micro-Architecture Details
- Check `make ptx P=01_elementwise_vec_add`: v0/v1 emit `LDG.E` (32-bit); v2 emits `LDG.E.128` and `STG.E.128` (4x fewer load/store instructions in flight, better memory-level parallelism per warp scheduler).
- Use `__restrict__` on pointer arguments so `nvcc` knows `A`, `B`, `C` do not alias and can schedule `LDG.E.128` aggressively.
