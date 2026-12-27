# 07 — Fused Transformer Activations (`SwiGLU` & `Bias + GELU`)

## Goal
Implement fused FFN activation kernels used in modern Transformers (LLaMA/Mistral `SwiGLU`, GPT/BERT `Bias + GELU`) and measure the memory-traffic reduction of kernel fusion:
1. **Fused SwiGLU**: `out[i] = silu(gate[i]) * up[i]` where `silu(x) = x / (1 + exp(-x))`
2. **Fused Bias + GELU (tanh approx)**:
   $$\text{gelu}(z) = 0.5 \, z \left(1 + \tanh\!\left(\sqrt{\frac{2}{\pi}}(z + 0.044715\,z^3)\right)\right), \quad z = x_{r,c} + b_c$$

## Shapes & Memory Budget
- Edge tests: `SwiGLU` (`N = 1, 7, 1023, 65537`), `Bias+GELU` (`(16, 33)`, `(64, 768)`)
- Benchmark (`SwiGLU`): `R = 2048, D = 11008` FP32 (~`22.5M` elems -> `90 MiB * 3 = 270 MiB` traffic >> 2 MiB L2)
- Benchmark (`Bias+GELU`): `R = 4096, D = 4096` FP32 (`128 MiB` traffic)

## Optimization Ladder (`--version`)
- **v0**: Unfused / scalar baseline (2-kernel unfused SwiGLU writes intermediate `silu(gate)` to GDDR6 -> 5x traffic instead of 3x!)
- **v1**: Single-kernel fused scalar (`SwiGLU` & `Bias+GELU`)
- **v2**: Fused `float4` (128-bit) vectorized + fast math (`__expf`, `__fdividef`)

## Commands
```bash
make run P=07_fused_activations ARGS="--version 0"
make run P=07_fused_activations ARGS="--all-versions"
```
