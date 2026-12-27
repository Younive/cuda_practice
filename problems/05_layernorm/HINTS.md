# Hints — 05 Row-Wise LayerNorm

## Level 1 — Avoid Catastrophic Cancellation
- Computing $\text{Var} = E[x^2] - (E[x])^2$ in a single pass is fast, **but** loses precision in FP32 when `mean >> std` (e.g., `x ~ 1000 + N(0, 1)`).
- **Welford's online algorithm** stays numerically stable in 1 pass by maintaining `(count, mean, m2)`:
  ```cpp
  count += 1;
  float delta = x - mean;
  mean += delta / count;
  float delta2 = x - mean;
  m2 += delta * delta2;
  ```

## Level 2 — Parallel Welford Combine (Chan's Formula)
- Two partial Welford states `A = (n_a, mu_a, m2_a)` and `B = (n_b, mu_b, m2_b)` combine associatively:
  ```cpp
  if (b.count == 0) return a;
  if (a.count == 0) return b;
  int count = a.count + b.count;
  float delta = b.mean - a.mean;
  float mean = a.mean + delta * (static_cast<float>(b.count) / count);
  float m2 = a.m2 + b.m2 + delta * delta * (static_cast<float>(a.count) * b.count / count);
  ```
- Reduce `(count, mean, m2)` across a warp using three `__shfl_down_sync` calls, then across warps in shared memory!
- Final inverse standard deviation: `float inv_std = rsqrtf(m2 / D + eps);`.

## Level 3 — Vectorized `float4` + SMEM Caching (`sm_86`)
- At `D = 4096` FP32, one row is `16 KiB`. That fits comfortably in `sm_86`'s `100 KiB` SMEM/SM (up to 6 concurrent blocks/SM!).
- Load `X[r]` with `float4`, update thread-local Welford state for all 4 lanes, and stash the `float4` into SMEM so the normalization pass reads from SMEM instead of GDDR6.
- Check alignment (`(reinterpret_cast<uintptr_t>(xr) & 15) == 0 && (D % 4 == 0)`) and fall back gracefully for odd `D` (like `D = 1025`).
