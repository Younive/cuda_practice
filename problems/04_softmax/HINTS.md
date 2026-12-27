# Hints — 04 Row-Wise Safe & Online Softmax

## Level 1 — Why Safe Softmax Needs 3 Passes and How Online Softmax Cuts One
- Naive `exp(x[i])` overflows `float` (`> 88.7`). Safe softmax subtracts `m = max(row)` first, requiring 3 reads of global memory (`max`, `sum(exp(x-m))`, `exp(x-m)/sum`).
- **Online Softmax** maintains a running state `(m, d)` as it scans elements:
  ```cpp
  float m_new = fmaxf(m, x);
  d = d * expf(m - m_new) + expf(x - m_new);
  m = m_new;
  ```
  This combines Pass 1 and Pass 2 into a single global memory read!

## Level 2 — Parallel Online Softmax Reduction (Warp & Block)
- Two partial states `(m_a, d_a)` and `(m_b, d_b)` combine associatively!
  ```cpp
  struct MD { float m; float d; };
  __device__ __forceinline__ MD md_combine(MD a, MD b) {
      float m_new = fmaxf(a.m, b.m);
      float d_new = a.d * expf(a.m - m_new) + b.d * expf(b.m - m_new);
      return {m_new, d_new};
  }
  ```
  Initialize identity element to `{-FLT_MAX, 0.0f}`. (Guard `expf(-FLT_MAX - (-FLT_MAX))` -> avoid `NaN` when both `a.d == 0 && b.d == 0`, or check `if (a.d == 0.0f) return b; if (b.d == 0.0f) return a;`!)
- Reduce `MD` across a warp using two `__shfl_down_sync` calls (one for `.m`, one for `.d`), then across warps in SMEM!

## Level 3 — Vectorization & Avoiding the 2nd Global Read
- When `C` is a multiple of 4 (and row start `x + row * C` is 16-byte aligned), load `float4` to saturate GDDR6 bandwidth.
- When `C <= 4096` (16 KiB per row), you can cache the entire row in shared memory (or registers when `C <= 1024` with 256 threads -> only 4 floats/thread!), turning Softmax into a **true 1-read + 1-write** kernel!
- Use `__expf()` if slightly relaxed tolerance is acceptable, or standard `expf()` for strict `1e-5` accuracy (`expf` is still fast on `sm_86` because the kernel is memory-bound).
