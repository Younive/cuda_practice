# 13 — Fused Chunked Cross-Entropy Loss (Online Log-Sum-Exp)

## Goal
Compute per-token Cross-Entropy Loss directly from LM-head logits `logits[M, V]` and integer class targets `targets[M]` **without materializing `probs[M, V]` in GDDR6**:
$$\text{loss}_r = \begin{cases} 0 & \text{if } \text{target}_r = -100 \\ \log\!\left(\sum_{v=0}^{V-1} \exp(x_{r,v} - m_r)\right) + m_r - x_{r,\text{target}_r} & \text{otherwise} \end{cases}$$

## Shapes & Memory Budget
- Edge tests: `(M=16, V=17)`, `(M=32, V=513)`, `(M=64, V=4096)` (includes `ignore_index = -100` rows!)
- Benchmark (LLaMA-style LM Head): `M = 1024, V = 32000` FP32 (`125 MiB` read-only traffic >> 2 MiB L2; zero `125 MiB` `probs` allocation!)

## Optimization Ladder (`--version`)
- **v0**: 2-pass safe log-sum-exp (pass 1 max -> pass 2 sum_exp -> loss)
- **v1**: **Single-pass Online Log-Sum-Exp** (maintains running `(m, d)` across `V`, reading `logits` from GDDR6 only ONCE!)
- **v2**: `float4` vectorized single-pass Online Log-Sum-Exp

## Commands
```bash
make run P=13_fused_cross_entropy ARGS="--version 0"
make run P=13_fused_cross_entropy ARGS="--all-versions"
```
