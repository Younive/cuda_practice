# 10 — Fused Rotary Positional Embedding (RoPE) for Q and K

## Goal
Apply Rotary Positional Embedding (LLaMA / NeoX split-half convention) in-place to query tensor `Q[B, S, H_q, D]` and key tensor `K[B, S, H_kv, D]` using precomputed `cos_table[S, D/2]` and `sin_table[S, D/2]`:
$$x'_{i} = x_i \cos\theta_{s,i} - x_{i + D/2} \sin\theta_{s,i}$$
$$x'_{i + D/2} = x_{i + D/2} \cos\theta_{s,i} + x_i \sin\theta_{s,i}$$
for $0 \le i < D/2$.

## Shapes & Memory Budget
- Edge tests: `B=1, S=17, H_q=4, H_kv=2, D=64`; `B=2, S=129, H_q=8, H_kv=4, D=128`
- Benchmark (LLaMA-style GQA): `B=4, S=2048, H_q=16, H_kv=4, D=128` FP32 (`Q = 64 MiB`, `K = 16 MiB` -> in-place R+W = **`160 MiB`** traffic >> 2 MiB L2)

## Optimization Ladder (`--version`)
- **v0**: Two separate scalar launches (one for `Q`, one for `K`), 1 thread per pair `(i, i + D/2)`
- **v1**: **Fused single-kernel Q + K** RoPE (maps `(b, s)` to a block/grid covering `H_q + H_kv` heads -> loads `cos/sin` once from L1/L2, eliminates 2nd launch!)
- **v2**: Vectorized `float4` (`4` pairs per thread) + SMEM caching of `cos[s]`/`sin[s]` across all `H_q + H_kv` heads of token `(b, s)`

## Commands
```bash
make run P=10_rope ARGS="--version 0"
make run P=10_rope ARGS="--all-versions"
```
