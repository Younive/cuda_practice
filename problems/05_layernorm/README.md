# 05 — Row-Wise LayerNorm (2-Pass vs Parallel Welford)

## Goal
Compute Layer Normalization along the last dimension of `X[R, D]` with learnable affine parameters `gamma[D]` and `beta[D]`:
$$\mu_r = \frac{1}{D}\sum_{d=0}^{D-1} x_{r,d}, \quad \sigma_r^2 = \frac{1}{D}\sum_{d=0}^{D-1}(x_{r,d} - \mu_r)^2$$
$$y_{r,d} = \frac{x_{r,d} - \mu_r}{\sqrt{\sigma_r^2 + \epsilon}} \cdot \gamma_d + \beta_d$$

## Shapes & Memory Budget
- Edge tests: `(16, 1)`, `(32, 33)`, `(64, 768)`, `(64, 1025)`, `(128, 2048)`
- Benchmark: `R = 4096, D = 4096` FP32 (`64 MiB` read `X` + `64 MiB` write `Y` = **`128 MiB`** traffic >> 2 MiB L2; `gamma`/`beta` are 16 KiB each and stay resident in L2)

## Optimization Ladder (`--version`)
- **v0**: 2-pass naive (pass 1 mean -> pass 2 variance -> pass 3 normalize)
- **v1**: **Parallel Welford's Online Algorithm** (computes mean + M2 in a single pass with associative warp/block Welford combine)
- **v2**: `float4` vectorized single-pass Welford + SMEM row caching (1 global read of `X` + 1 global write of `Y`)

## Commands
```bash
make run P=05_layernorm ARGS="--version 0"
make run P=05_layernorm ARGS="--all-versions"
```
