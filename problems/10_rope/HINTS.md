# Hints — 10 Fused RoPE (Rotary Positional Embedding)

## Level 1 — Split-Half vs Interleaved Layout
- **NeoX / LLaMA split-half layout** (used in this problem): pairs element `i` with `i + D/2` for `i in [0, D/2)`. This is vastly superior for GPU vectorization because `x[0..D/2-1]` and `x[D/2..D-1]` are both contiguous in memory -> load `float4` from first half, load `float4` from second half, rotate 4 pairs simultaneously!
- *(Note: GPT-J interleaved layout pairs `(2*i, 2*i + 1)`, which instead uses `float2` loads).*

## Level 2 — Fusing Q and K Across GQA Heads
- Notice `Q` has `H_q` heads and `K` has `H_kv` heads, both sharing the exact same `(b, s)` token position and `cos_table[s, :]` / `sin_table[s, :]`!
- Launch one block per token `(b, s)` (total `B * S` blocks, e.g., `8192` blocks on 20 SMs!).
- Inside each block:
  1. Cooperatively load `cos_table[s, 0..D/2-1]` and `sin_table[s, 0..D/2-1]` into shared memory (`D * 4` bytes = only `512` bytes for `D = 128`!).
  2. Loop/stride over all `h in [0, H_q + H_kv)`: if `h < H_q`, rotate `Q[b, s, h, :]`; else rotate `K[b, s, h - H_q, :]`.

## Level 3 — Vectorized `float4` Rotation
- Since `D` is typically `64` or `128`, `half_D = D / 2` is `32` or `64` (divisible by 4!).
- Each thread reads `float4 x0`, `float4 x1`, `float4 c`, `float4 s`, computes:
  ```cpp
  float4 o0 = make_float4(x0.x*c.x - x1.x*s.x, ...);
  float4 o1 = make_float4(x1.x*c.x + x0.x*s.x, ...);
  ```
  and writes `o0` and `o1` back in-place with `STG.E.128`.
- Warning for in-place updates: **read BOTH `x0` and `x1` into registers before writing either `o0` or `o1`!**
