# Hints — 06 FP16 RMSNorm

## Level 1 — Why FP32 Accumulation Is Mandatory
- FP16 max finite value is `65504`. Summing `4096` squared activations in FP16 overflows to `Inf` almost immediately.
- Always convert loaded `__half` values to `float` (`__half2float` or `__half22float2`), accumulate `sq_sum += f * f` in `float`, compute `float inv_rms = rsqrtf(sq_sum / D + eps)`, then convert back with `__float2half` or `__float22half2_rn`.

## Level 2 — `half2` and 128-bit `float4` Packing
- A `float4` is 16 bytes = **8 `__half` elements** = **4 `__half2` elements**.
- You can reinterpret a 16-byte-aligned `const __half*` row as `const float4*`, load a `float4` in one `LDG.E.128`, then unpack it via a small union or `reinterpret_cast<const __half2*>(&v)`:
  ```cpp
  float4 raw = xr4[i];
  const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
      float2 f = __half22float2(h2[k]);
      sum_sq += f.x * f.x + f.y * f.y;
  }
  ```

## Level 3 — Single-Pass Caching on `sm_86`
- At `D = 4096` FP16, a full row is only **`8 KiB`**!
- With `256` threads per block, each thread holds `4096 / 256 = 16` FP16 elements (`2` `float4` registers = 8 32-bit registers) OR stashes the row in `8 KiB` of SMEM.
- Zero second global read of `X` -> true theoretical 2x traffic (`read X + write Y`).
- Always guard `float4` path with `((D & 7) == 0)` and 16-byte pointer alignment checks for odd `D` like `D = 33`.
