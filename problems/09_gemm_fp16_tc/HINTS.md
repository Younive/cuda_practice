# Hints — 09 FP16 Tensor Core GEMM (`sm_86`)

## Level 1 — WMMA Basics (`v0`)
- Include `<mma.h>` and `using namespace nvcuda;`.
- Declare fragments:
  ```cpp
  wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
  ```
- Remember: WMMA operations are **warp-collective** (all 32 threads in the warp must participate!).
- `wmma::store_matrix_sync` stores `float` to a staging SMEM buffer (or you can convert to `__half` in SMEM / via `wmma::fragment<..., __half>`), then write `__half` to `C`.

## Level 2 — Direct PTX `mma.sync.m16n8k16` & `ldmatrix` (`v1`)
- `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` computes a `16 x 8` FP32 output tile per warp from `A (16x16 row-major)` and `B (16x8 col-major, i.e., transposed from row-major B[K, N])`:
  - `A`: 4 `uint32_t` registers (`a0..a3`) loaded via `ldmatrix.sync.aligned.m8n8.x4.shared.b16`
    - Lane `l` points to SMEM row `l % 16`, col `(l / 16) * 8`.
  - `B`: 2 `uint32_t` registers per `16x8` tile (or 4 registers for two side-by-side `16x8` tiles = `16x16`) loaded via `ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16`
    - Lane `l` points to SMEM row `l % 16`, col `(l / 16) * 8`!
  - `D/C`: 4 `float` registers (`d0..d3`):
    - `g = lane >> 2` (`0..7`), `t = lane & 3` (`0..3`)
    - `d0 -> (g, 2*t)`, `d1 -> (g, 2*t + 1)`, `d2 -> (g + 8, 2*t)`, `d3 -> (g + 8, 2*t + 1)`.

## Level 3 — Bank-Conflict-Free SMEM & `cp.async` Pipeline (`v2`)
- Tile size `BM=128, BN=128, BK=32` with `256` threads (`8` warps arranged `4 x 2`):
  - Each warp computes a `32 x 64` output tile = `2` (`M`) × `8` (`N`) `m16n8k16` tiles = `64` FP32 accumulators/thread.
  - SMEM per stage: `As[128][32+8]` (`10 KiB`) + `Bs[32][128]` (`8 KiB`) = `18 KiB` -> **double-buffered = `36 KiB`** (fits inside the 48 KiB default, allowing 2 blocks/SM on `sm_86`'s 100 KiB SMEM/SM!).
- Why `+8` halfs on `As` (`40` halfs = `80` bytes = `20` banks)? Rows `0..7` start at banks `0, 20, 8, 28, 16, 4, 24, 12` (mod 32) — all 8 consecutive `ldmatrix` rows hit completely disjoint 4-bank groups -> **0 bank conflicts**!
- Why XOR swizzle on `Bs[32][128]` (16 chunks of 16 bytes per row)? Index chunk `c` at row `r` as `c ^ (r & 7)`. Both `cp.async` stores (16 bytes/thread) and `ldmatrix.trans` loads hit 0 bank conflicts with zero padding overhead!
- Verify `HMMA.16816.F32`, `LDSM`, and `LDGSTS` appear in `make ptx P=09_gemm_fp16_tc`.
- **Critical `sm_86` register cliff**: Double-buffering can push register usage just above `128` regs/thread (e.g. `130`), cutting occupancy in half from 2 blocks/SM to 1 block/SM! Add `__launch_bounds__(256, 2)` to cap at `128` regs with zero spills.
