# Hints — 07 Fused Transformer Activations

## Level 1 — Why Kernel Fusion Matters
- Unfused `SwiGLU` runs:
  1. `tmp = silu(gate)` (1 read + 1 write = 2N floats)
  2. `out = tmp * up` (2 reads + 1 write = 3N floats)
  Total = **5N floats** across GDDR6!
- Fused `SwiGLU` reads `gate` and `up` once and writes `out` once -> **3N floats** (**1.67x** theoretical speedup just from eliminating `tmp`!).

## Level 2 — Math & Vectorization
- For `SwiGLU`, compute `float s = g / (1.0f + expf(-g)); out = s * u;`.
- For `Bias + GELU`, each element at flat index `i` uses `bias[i % D]`. When `D % 4 == 0`, you can load `float4` from `x`, `bias`, and store `float4` to `out` cleanly using `(i % d4)` where `d4 = D / 4`!
- Remember: in `v0`, the harness provides a scratch buffer `tmp` (or you can test fused directly; v0 is meant to illustrate the unfused traffic penalty).

## Level 3 — Fast Math on `sm_86`
- `tanhf(u)` is implemented in CUDA as a multi-instruction sequence; for `|u| < 10`, `__expf` / `tanhf` has tiny error (< `1e-5`) and compiles down to `MUFU.EX2` SFU instructions.
- Since both kernels have low arithmetic intensity (~0.5–1.5 FLOP/byte << 30 FLOP/byte ridge point), `float4` `LDG.E.128`/`STG.E.128` + grid-stride loops drive you straight to the GDDR6 bandwidth ceiling.
