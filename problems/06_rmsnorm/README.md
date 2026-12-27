# 06 — FP16 RMSNorm with FP32 Accumulation (LLaMA / Qwen Style)

## Goal
Compute Root Mean Square Normalization on FP16 activations `X[R, D]` with FP16 weights `W[D]` and FP16 output `Y[R, D]`, accumulating sum-of-squares in **FP32** to avoid overflow:
$$\text{RMS}(x_r) = \sqrt{\frac{1}{D}\sum_{d=0}^{D-1} x_{r,d}^2 + \epsilon}, \quad y_{r,d} = \text{fp16}\!\left(\frac{x_{r,d}}{\text{RMS}(x_r)} \cdot w_d\right)$$

## Shapes & Memory Budget
- Edge tests: `(16, 8)`, `(32, 33)`, `(64, 768)`, `(128, 2048)`, `(64, 4096)`
- Benchmark: `R = 8192, D = 4096` FP16 (`64 MiB` read `X` + `64 MiB` write `Y` = **`128 MiB`** traffic >> 2 MiB L2)

## Optimization Ladder (`--version`)
- **v0**: Scalar FP16 load -> FP32 sum-of-squares -> warp/block reduce -> normalize
- **v1**: `half2` (32-bit, 2× FP16) vectorized loads/stores with FP32 accumulation
- **v2**: `float4` (128-bit, **8× FP16** per transaction!) vectorized load + register/SMEM caching so `X` is read from GDDR6 only once

## Commands
```bash
make run P=06_rmsnorm ARGS="--version 0"
make run P=06_rmsnorm ARGS="--all-versions"
```
