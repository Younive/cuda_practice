# Hints — 08 FP32 SGEMM Mastery

## Level 1 — Arithmetic Intensity & Why Tiling Is Only Step 1
- **v0** loads `2 * K` floats from GDDR6 per output element (`AI = 0.25 FLOP/byte` -> severely memory-bound!).
- **v1 (`32x32` SMEM tile)** reduces global reads by `32x`, raising global AI to `8 FLOP/byte`, **but** every FMA still issues two SMEM loads (`LDS`) per `FFMA` -> bottlenecked on SMEM bandwidth & instruction issue!
- **v2 (2D Register Blocking, `TM=8, TN=8`)**: Each thread computes an `8 x 8` micro-tile (`64` accumulators in registers!) by loading an `8`-element column `regA[8]` from `As` and an `8`-element row `regB[8]` from `Bs`, then performing `8 x 8 = 64` outer-product `FFMA`s per `k` step (`16` SMEM loads for `64` FMAs -> `4:1` FMA:LDS ratio!).

## Level 2 — `float4` Vectorization & Transposing `As` in Shared Memory
- With `BM=128, BN=128, BK=8` and `256` threads/block:
  - `A` tile has `128 * 8 = 1024` floats = `256` `float4`s -> **1 `float4` load per thread**!
  - `B` tile has `8 * 128 = 1024` floats = `256` `float4`s -> **1 `float4` load per thread**!
- Store `As` transposed as `As[BK][BM]` (or `As[BK][BM + 4]` to dodge any bank conflict):
  - Global load of `A` reads 4 contiguous `k` values (`a0, a1, a2, a3`) via `float4`, then scatters them into `As[k0..k3][row]`.
  - Inner compute loop then loads `regA[0..3]` and `regA[4..7]` via contiguous `float4` (`LDS.128`) along `BM`!

## Level 3 — Double Buffering & `cp.async` on `sm_86`
- Allocate `As[2][BK][BM]` and `Bs[2][BK][BN]` (only `2 * 8 KiB = 16 KiB` total SMEM -> easily allows 2+ blocks/SM on `sm_86`'s `100 KiB` SMEM/SM!).
- Remember `sm_86` register limit: `256` threads × `~96` regs = `24,576` regs/block -> `2` blocks/SM (`512` threads = `16` warps/SM, `33%` occupancy — plenty for compute-bound SGEMM!). Check `make ptx P=08_gemm_fp32` to confirm **0 bytes spill stores/loads**.
- With `cp.async.cg.shared.global`, `B` tile rows are contiguous in both global and shared memory (`16`-byte `cp.async` directly from `B` -> `Bs[next]`)! Prefetch `tile + 1` before computing `tile`, wait via `cp.async.wait_group 0` + `__syncthreads()`, and swap buffers `buf ^= 1`.
