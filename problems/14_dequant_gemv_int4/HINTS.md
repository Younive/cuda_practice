# Hints — 14 W4A16 INT4 Dequant GEMV

## Level 1 — Why W4A16 Beats FP16 by ~3.5x on Decode (`M = 1`)
- GEMV has arithmetic intensity ~`1 FLOP/byte` in FP16 (`2` FLOPs per `2`-byte weight -> completely memory-bound on GDDR6!).
- Packing weights to 4 bits cuts GDDR6 traffic by **~3.76x** (`0.5` bytes/weight + `4` bytes scale/zero per `128` weights = `0.531` bytes/weight vs `2.0` bytes/weight in FP16!).
- Because dequantization happens **purely in registers** on the fly, the extra integer shift/mask/FMA instructions are completely hidden behind GDDR6 latency!

## Level 2 — Coalesced Warp-Per-Row Mapping (`v1`)
- In `v0`, adjacent threads process rows `n` and `n + 1`, whose weights sit `K / 8` `uint32_t`s apart (`2048` bytes apart at `K = 4096`) -> 100% uncoalesced!
- In `v1`, assign **1 warp (32 lanes) per output row `n`**:
  - Each `uint32_t` holds `8` weights, so one warp loading `32` consecutive `uint32_t`s covers `32 * 8 = 256` consecutive `K` elements (**2 full groups of 128**!) in a single coalesced 128-byte cache line!
  - Notice `lane = 0..15` all belong to group `g0`, and `lane = 16..31` all belong to group `g0 + 1` -> `scales[n, g]` and `zeros[n, g]` are uniform across half-warps (1 broadcast load)!
  - Unpack 8 weights from `uint32_t packed`:
    ```cpp
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float w = (static_cast<float>((packed >> (4 * j)) & 0xF) - z) * s;
        acc = fmaf(w, x_vals[j], acc);
    }
    ```
  - Finish with `warp_reduce_sum(acc)` and lane 0 writes `y[n] = __float2half(acc)`.

## Level 3 — SMEM `x` Reuse + `uint4` (32 Weights/Load) (`v2`)
- Launch `4` warps (`128` threads) per block handling `4` output rows (`n = blockIdx.x * 4 + warp_id`).
- Cooperatively load `x[0..K-1]` into shared memory (`4096 * 2 = 8 KiB` — tiny!) once per block so all 4 warps read `x` from SRAM instead of L1/L2.
- Each lane loads a `uint4` (16 bytes = `4` `uint32_t`s = **`32` INT4 weights**, aligned cleanly to 4 consecutive groups when 16 lanes cover `512` elements or 4 lanes cover 1 group of `128`!):
  - Wait: check the group alignment! `32` consecutive `K` elements inside `128`-element groups (`128 / 32 = 4`) means **all 32 weights in a `uint4` share the EXACT SAME `(scale, zero)`**!
  - So per `uint4` load, you only look up `scale` and `zero` **ONCE** for all 32 FMAs!
