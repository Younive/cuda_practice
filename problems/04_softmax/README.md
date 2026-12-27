# 04 — Row-Wise Safe & Online Softmax

## Goal
Compute numerically stable row-wise Softmax on a 2D FP32 tensor `X[R, C]`:
$$y_{r, c} = \frac{\exp(x_{r, c} - m_r)}{\sum_{j=0}^{C-1} \exp(x_{r, j} - m_r)}, \quad m_r = \max_j x_{r, j}$$

## Shapes & Memory Budget
- Edge tests: `(16, 1)`, `(16, 7)`, `(32, 33)`, `(64, 513)`, `(128, 1024)`
- Benchmark 1 (Attention score regime): `R = 4096, C = 1024` (`32 MiB` R+W traffic)
- Benchmark 2 (LM-head vocab regime): `R = 512, C = 32000` (`125 MiB` R+W traffic >> 2 MiB L2)

## Optimization Ladder (`--version`)
- **v0**: 3-pass Safe Softmax (1 block per row: pass 1 max -> pass 2 sum_exp -> pass 3 normalize)
- **v1**: **Online Softmax** (Milakov & Gimelshein) — fuses max + sum_exp into a single pass (2 global passes total instead of 3!)
- **v2**: Vectorized `float4` Online Softmax (plus warp-per-row fast path when `C <= 1024` or SMEM row caching when row fits in SRAM!)

## Commands
```bash
make run P=04_softmax ARGS="--version 0"
make run P=04_softmax ARGS="--all-versions"
```
