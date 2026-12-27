# Hints — 13 Fused Cross-Entropy Loss

## Level 1 — Memory Savings & `ignore_index`
- Unlike Softmax (`04_softmax`), Cross-Entropy only outputs **1 float per row** (`losses[r]`), NOT `V` floats!
- That means with Online Softmax `(m, d)`, Cross-Entropy does **NOT** even need a second normalization pass! You read `logits[r, :]` **once**, reduce `(m, d)` across the block, and thread 0 writes:
  ```cpp
  losses[r] = logf(d) + m - logits_r[target];
  ```
- Handle `target == -100` (or `target < 0 || target >= V`) at the very top of the kernel: thread 0 writes `losses[r] = 0.0f` and the whole block returns early!

## Level 2 — Single-Pass `(m, d)` Reduction
- Reuse the associative `MD { float m, d; }` combine from `04_softmax`:
  ```cpp
  if (a.d == 0.0f) return b;
  if (b.d == 0.0f) return a;
  float m_new = fmaxf(a.m, b.m);
  float d_new = a.d * expf(a.m - m_new) + b.d * expf(b.m - m_new);
  return {m_new, d_new};
  ```
- Each thread loops over `v = tid, tid + blockDim.x, ...`, updating its local `MD`, then warp-reduces (`__shfl_down_sync`) and block-reduces via SMEM (`32` `MD` entries).

## Level 3 — `float4` Vectorization (`sm_86`)
- At `V = 32000` (`32000 % 4 == 0`), each row is `128 KiB` (16-byte aligned!).
- Reading `float4` (`LDG.E.128`) and computing the 4-element local max `m4 = max(x, y, z, w)` before combining `MD{m4, exp(x-m4)+...}` cuts `md_combine` calls by `4x` AND maximizes GDDR6 read throughput!
- For odd `V` (like `V = 513`), check `((reinterpret_cast<uintptr_t>(row) & 15) == 0)` and handle the `[v4*4, V)` tail cleanly.
