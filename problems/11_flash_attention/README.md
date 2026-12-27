# 11 — FlashAttention Forward (Causal & Non-Causal, Tiled SRAM + Online Softmax)

## Goal
Implement fused IO-aware Scaled Dot-Product Attention without materializing the $O(N^2)$ attention matrix in GDDR6:
$$O = \text{softmax}\!\left(\frac{Q K^T}{\sqrt{D}} + M_{\text{causal}}\right) V$$
with layout `Q, K, V, O: [B, H, N, D]` (FP32, `D = 64`).

## Shapes & Memory Budget
- Edge tests: `(B=1, H=2, N=64, D=64)` (non-causal & causal), `(B=2, H=4, N=131, D=64)` (non-causal & causal), `(B=1, H=2, N=256, D=64)` (causal)
- Benchmarks:
  - `B=2, H=8, N=1024, D=64` (non-causal & causal)
  - `B=2, H=8, N=2048, D=64` (causal — materialized score matrix would be `2 * 8 * 2048^2 * 4 = 256 MiB`; FlashAttention uses `0` extra HBM!)

## Optimization Ladder (`--version`)
- **v0**: Basic SRAM-tiled FlashAttention (`Br=32, Bc=32`, 1 thread per query row) — teaches exact online softmax rescaling `(m_i, l_i, O_i)`
- **v1**: FlashAttention-2 style warp-cooperative kernel (`Br=32, Bc=32`, 4 warps/block):
  - Keeps `O` accumulator in registers across all KV tiles (writes `O` to HBM once at the end!)
  - Warp-shuffle softmax across `Bc = 32` keys (zero `__syncthreads()` inside softmax)
  - Early-exit causal masking (skips all `kv_start > q_end` tiles -> 2x faster on causal attention!)

## Commands
```bash
make run P=11_flash_attention ARGS="--version 0"
make run P=11_flash_attention ARGS="--all-versions"
```
