# 01 — Elementwise Vector Addition (`C = A + B`)

## Goal
Implement FP32 vector addition `C[i] = A[i] + B[i]` for `0 <= i < N` and reach the empirical GDDR6 memory bandwidth ceiling of your RTX 3050 Ti (`make probe`).

## Shapes & Memory Budget
- Edge tests: `N = 1, 3, 4, 7, 1023, 1000003` (non-multiple-of-4 tails)
- Benchmark: `N = 16,777,216` FP32 (`64 MiB` per array, **`192 MiB`** total read+write traffic >> 2 MiB L2)
- Arithmetic Intensity: `1 FLOP / 12 bytes = 0.083 FLOP/byte` (strictly **memory-bound**)

## Optimization Ladder (`--version`)
- **v0**: Naive 1 element per thread (`idx = blockIdx.x * blockDim.x + threadIdx.x`)
- **v1**: Grid-stride loop (fixed grid proportional to 20 SMs)
- **v2**: 128-bit vectorized `float4` loads & stores (`LDG.E.128` / `STG.E.128`) with safe scalar tail handling

## Commands
```bash
make run P=01_elementwise_vec_add ARGS="--version 0"
make run P=01_elementwise_vec_add ARGS="--all-versions"
make ptx P=01_elementwise_vec_add
```
