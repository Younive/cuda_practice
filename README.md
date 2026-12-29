# CUDA Kernel Practice (`sm_86` / RTX 3050 Ti)

Standalone, zero-dependency CUDA kernel practice suite tailored for an **NVIDIA GeForce RTX 3050 Ti Laptop GPU** (`sm_86`, 20 SMs, 4 GiB GDDR6, 176.03 GB/s, 2 MiB L2, CUDA 11.5).

Covers memory-bound fundamentals, non-matmul normalization/activation kernels, FP32 & FP16 Tensor Core GEMM, Transformer-specific kernels, and W4A16 quantized LLM inference.

---

## Quick Start

1. **Calibrate your hardware roofline baseline** (measures empirical GDDR6 bandwidth and cuBLAS FP32/FP16 TFLOP/s):
   ```bash
   make probe
   ```
2. **Pick a problem** (start at `01_elementwise_vec_add`), read its `README.md`, and implement `problems/<P>/kernel.cu`:
   ```bash
   make run P=01_elementwise_vec_add ARGS="--version 0"
   ```
3. **Stuck?** Read `problems/<P>/HINTS.md` progressively (Level 1 -> Level 2 -> Level 3).
4. **Compare against the reference solution & walkthrough** (kept separately under `solutions/`, see [`solutions/README.md`](solutions/README.md) and `solutions/<P>/WALKTHROUGH.md`):
   ```bash
   make run P=01_elementwise_vec_add SOL=1 ARGS="--version 2"
   ```
5. **Inspect register usage, spills, and SASS**:
   ```bash
   make ptx P=08_gemm_fp32
   ```

---

## Curriculum Map

| # | Problem | Track | Primary Metric | Key Concepts |
| :-: | :--- | :--- | :--- | :--- |
| 01 | `01_elementwise_vec_add` | Memory & Reduction | GB/s | Coalescing, grid-stride loop, `float4` 128-bit LDG/STG |
| 02 | `02_transpose` | Memory & Reduction | GB/s | SMEM tiling, bank conflicts, `+1` pad vs XOR swizzle |
| 03 | `03_reduce_sum` | Memory & Reduction | GB/s | Warp shuffle `__shfl_down_sync`, vectorized reduction |
| 04 | `04_softmax` | Norms & Activations | GB/s | Safe softmax, Online Softmax (Milakov), vocab vs attn shapes |
| 05 | `05_layernorm` | Norms & Activations | GB/s | 2-pass vs Welford online algorithm, parallel Welford combine |
| 06 | `06_rmsnorm` | Norms & Activations | GB/s | FP16 I/O + FP32 accum, `rsqrtf`, `half2`/`float4` vectorization |
| 07 | `07_fused_activations` | Norms & Activations | GB/s | Kernel fusion (`Bias+GELU`, `SwiGLU`), HBM traffic reduction |
| 08 | `08_gemm_fp32` | GEMM Mastery | TFLOP/s (% cuBLAS) | SMEM tiling, 2D register blocking, `float4`, `cp.async` |
| 09 | `09_gemm_fp16_tc` | GEMM Mastery | TFLOP/s (% cuBLAS) | `nvcuda::wmma`, PTX `mma.sync.m16n8k16`, `ldmatrix`, swizzle |
| 10 | `10_rope` | Transformer Kernels | GB/s | Split-half RoPE, fused Q+K rotation, `float2` loads |
| 11 | `11_flash_attention` | Transformer Kernels | TFLOP/s | Tiled SRAM attention, online softmax rescaling, causal skip |
| 12 | `12_flash_decoding_kv_cache` | Transformer Kernels | GB/s | Split-K KV-cache decode (`S_q=1`), GQA, 2-stage LSE merge |
| 13 | `13_fused_cross_entropy` | Transformer Kernels | GB/s | Chunked online log-sum-exp, zero `probs` materialization |
| 14 | `14_dequant_gemv_int4` | LLM Quantization | GB/s (vs FP16) | W4A16 group-wise INT4 unpack, warp dot-product, SMEM `x` |

---

## Useful Make Targets

```bash
make probe                                    # Run hardware + cuBLAS baseline probe
make build P=04_softmax                       # Build starter kernel
make run P=04_softmax ARGS="--version 1"      # Build & run starter kernel version 1
make run P=04_softmax SOL=1 ARGS="--version 2"# Build & run reference solution version 2
make ptx P=08_gemm_fp32                       # Show ptxas regs/SMEM/spills + SASS count
make ncu P=04_softmax ARGS="--bench-only"     # Profile with Nsight Compute
make build-all                                # Compile all 14 starters
make test-solutions                           # Build & verify all 14 reference solutions
make clean                                    # Remove build/
```

See [HARDWARE.md](HARDWARE.md) for detailed `sm_86` specs, occupancy tables, and PTX syntax.
