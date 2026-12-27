# 14 — W4A16 Weight-Only Quantized INT4 GEMV (LLM Token Generation Capstone)

## Goal
Implement group-wise **W4A16 GEMV** (`M = 1`, single-token LLM decode) — the primary kernel that enables running 7B quantized LLMs inside 4 GiB VRAM on an RTX 3050 Ti:
$$y_n = \sum_{k=0}^{K-1} x_k \cdot \left(\text{q}_{n, k} - z_{n, \lfloor k/G \rfloor}\right) \cdot s_{n, \lfloor k/G \rfloor}$$
where:
- `x`: `[K]` (`__half`) — input activation vector
- `W_packed`: `[N, K / 8]` (`uint32_t`) — 8 unsigned 4-bit weights packed per `uint32_t` (weight `j in 0..7` lives in bits `[4*j .. 4*j + 3]`)
- `scales`: `[N, K / G]` (`__half`), `zeros`: `[N, K / G]` (`__half`), group size `G = 128`
- `y`: `[N]` (`__half`) — output vector (accumulated in FP32)

## Shapes & Memory Budget
- Edge tests: `(K=128, N=64)`, `(K=512, N=257)`, `(K=4096, N=1024)`
- Benchmarks (compared directly against `cuBLAS` FP16 GEMV!):
  - `K = 4096, N = 4096` (`8 MiB` packed INT4 vs `32 MiB` FP16 -> **4x less memory traffic!**)
  - `K = 4096, N = 11008` (`22.5 MiB` packed INT4 vs `90 MiB` FP16 >> 2 MiB L2)

## Optimization Ladder (`--version`)
- **v0**: 1 thread per output row `n` (severely uncoalesced global loads across `N`)
- **v1**: **1 warp per output row** — coalesced `uint32_t` loads along `K`, in-register 4-bit shift-mask dequantization, warp-shuffle reduction
- **v2**: **Multi-warp block + SMEM cached `x` + `uint4` (128-bit = 32 weights!) vectorized loads** — reuses `x` across 4 output rows per block and saturates GDDR6 bandwidth

## Commands
```bash
make run P=14_dequant_gemv_int4 ARGS="--version 0"
make run P=14_dequant_gemv_int4 ARGS="--all-versions"
```
