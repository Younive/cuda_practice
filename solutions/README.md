# Reference Solutions & Deep-Dive Walkthroughs (`sm_86` / RTX 3050 Ti Laptop)

> **Spoiler Notice**: This directory contains complete reference implementations (`kernel.cu`) and micro-architectural walkthroughs (`WALKTHROUGH.md`) for all 14 labs. If you are practicing unassisted, work inside [`problems/`](../problems/) and consult `problems/<P>/HINTS.md` first.

---

## Hardware & Roofline Calibration Summary (`AGENTS.md` / `make probe`)

- **Target GPU**: NVIDIA GeForce RTX 3050 Ti Laptop GPU (`sm_86`, Ampere GA107, **20 SMs**, 2560 FP32 cores)
- **Occupancy Ceilings**: **1536 max threads/SM (48 warps/SM)**, 16 blocks/SM, 65,536 registers/SM (`<= 40` regs/thread for 100% occupancy; `<= 128` regs/thread for 2 blocks of 256 threads/SM), **100 KiB SMEM/SM** (`48 KiB` default/block, `99 KiB` opt-in)
- **Memory Hierarchy**: 4 GiB GDDR6 (`128-bit @ 5501 MHz` = **`176.03 GB/s` theoretical peak**), **`2048 KiB` (2 MiB) L2 cache**
- **Power-State Note**: Laptop P-states scale live clocks dynamically (`~145–160 GB/s` & `~7.5–9+ TFLOP/s` on AC boost vs `~20.54 GB/s` D2D & `~1.46 / 4.62 TFLOP/s` cuBLAS FP32/FP16-TC in battery/P8 mode). Always run `make probe` first and compare memory-bound kernels against the **live `device_probe` D2D ceiling** and compute-bound kernels against **live `cuBLAS`**.

---

## Master Walkthrough Index & Live Benchmark Summary

*Benchmarks below were captured via `make probe` (`20.54 GB/s` live D2D ceiling) + `make test-solutions` and `nvcc -arch=sm_86 --ptxas-options=-v`.*

| # | Lab | Walkthrough & Code | Optimization Ladder (`v0` $\to$ Best) | Best `ptxas` Resource Fit (`sm_86`) | Live RTX 3050 Ti Result (Best Version) |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 01 | `01_elementwise_vec_add` | [Walkthrough](01_elementwise_vec_add/WALKTHROUGH.md) · [Code](01_elementwise_vec_add/kernel.cu) | Scalar $\to$ Grid-Stride $\to$ `float4` `LDG.E.128` | `26` regs, `0 B` SMEM, **100% occ** (`48w`) | **`20.86 GB/s`** (~100% of live D2D bus) |
| 02 | `02_transpose` | [Walkthrough](02_transpose/WALKTHROUGH.md) · [Code](02_transpose/kernel.cu) | Strided write $\to$ SMEM $\to$ `+1` Pad $\to$ **XOR Swizzle** | `24` regs, `4 KiB` SMEM, **100% occ** (`48w`) | **`20.79 GB/s`** (0 bank conflicts, 0 B pad) |
| 03 | `03_reduce_sum` | [Walkthrough](03_reduce_sum/WALKTHROUGH.md) · [Code](03_reduce_sum/kernel.cu) | Modulo SMEM $\to$ Seq SMEM $\to$ `__shfl_down_sync` $\to$ `float4` | `18` regs, `128 B` SMEM, **100% occ** (`48w`) | **`21.58 GB/s`** (100% pure-read ceiling, `RED.E.ADD`) |
| 04 | `04_softmax` | [Walkthrough](04_softmax/WALKTHROUGH.md) · [Code](04_softmax/kernel.cu) | 3-Pass Safe $\to$ Online `(m, d)` $\to$ SMEM Cache + `float4` | `19–29` regs, `4 KiB` cache, **100% occ** | **`20.39 GB/s`** Attn (`1R+1W`), **`1.32×`** Vocab speedup |
| 05 | `05_layernorm` | [Walkthrough](05_layernorm/WALKTHROUGH.md) · [Code](05_layernorm/kernel.cu) | 2-Pass $\mu/\sigma^2$ $\to$ Parallel Welford $\to$ `float4` + `16 KiB` SMEM | `32` regs, `16.4 KiB` SMEM, **100% occ** (`6 blk/SM`) | **`20.36 GB/s`** (`99.1%` D2D, **`1.56×` over `v0`**) |
| 06 | `06_rmsnorm` | [Walkthrough](06_rmsnorm/WALKTHROUGH.md) · [Code](06_rmsnorm/kernel.cu) | Scalar FP16 $\to$ `half2` $\to$ `float4` (`8×` FP16) + `8 KiB` SMEM | `28` regs, `8.1 KiB` SMEM, **100% occ** (`48w`) | **`20.53 GB/s`** (**`99.95%` of live D2D bus**) |
| 07 | `07_fused_activations` | [Walkthrough](07_fused_activations/WALKTHROUGH.md) · [Code](07_fused_activations/kernel.cu) | Unfused `5N` SwiGLU $\to$ Fused `3N` $\to$ `float4` SwiGLU & Bias+GELU | `22–31` regs, `0 B` SMEM, **100% occ** (`48w`) | **`20.90 GB/s`** (**`1.695×` fusion speedup** vs `5/3 = 1.67×`) |
| 08 | `08_gemm_fp32` | [Walkthrough](08_gemm_fp32/WALKTHROUGH.md) · [Code](08_gemm_fp32/kernel.cu) | Naive $\to$ `32²` SMEM $\to$ `8×8` Reg Tile $\to$ `float4` Trans `As` $\to$ `cp.async` | `123` regs, `16 KiB` SMEM, `2 blk/SM` (`33.3%` occ) | **`2.28 TFLOP/s`** (**`14.0×` over `v0`**, `156%` live cuBLAS) |
| 09 | `09_gemm_fp16_tc` | [Walkthrough](09_gemm_fp16_tc/WALKTHROUGH.md) · [Code](09_gemm_fp16_tc/kernel.cu) | `wmma` $\to$ PTX `mma.sync.m16n8k16` + `ldmatrix` $\to$ `cp.async` + Swizzle | `128` regs, `36 KiB` SMEM, `2 blk/SM`, **0 spills** | **`4.58 TFLOP/s`** @ 2048 (**`20.4×` over `v0`**, `0.0` err vs cuBLAS) |
| 10 | `10_rope` | [Walkthrough](10_rope/WALKTHROUGH.md) · [Code](10_rope/kernel.cu) | 2-Kernel Scalar $\to$ Fused Q+K + `512 B` SMEM `cos/sin` $\to$ `float4` | `36` regs, `512 B` SMEM, **100% occ** (`48w`) | **`20.06 GB/s`** Q+K (`20.56 GB/s` incl. `cos/sin`) |
| 11 | `11_flash_attention` | [Walkthrough](11_flash_attention/WALKTHROUGH.md) · [Code](11_flash_attention/kernel.cu) | 1-Thread/Row SRAM Tile $\to$ **FA-2 Warp-Coop** + Reg `O` + Causal Skip | `72` regs, `28.1 KiB` SMEM, `0 B` stack, `3 blk/SM` | **`2.27×` over `v0`**, **`1.91×` causal skip**, `0 B` $N^2$ HBM |
| 12 | `12_flash_decoding_kv_cache` | [Walkthrough](12_flash_decoding_kv_cache/WALKTHROUGH.md) · [Code](12_flash_decoding_kv_cache/kernel.cu) | 1-Block/QHead $\to$ **Split-K LSE Merge** $\to$ GQA Shared KV `float4` | `40` regs, `16 blk/SM` (`1024`-block Split-K grid) | **`15.32 GB/s`** (**`4.89×` speedup** over SM-starved `v0`) |
| 13 | `13_fused_cross_entropy` | [Walkthrough](13_fused_cross_entropy/WALKTHROUGH.md) · [Code](13_fused_cross_entropy/kernel.cu) | 2-Pass Safe LSE $\to$ **1-Pass Online LSE** $\to$ `float4` Online LSE | `31` regs, `256 B` SMEM, `1` `BAR.SYNC`, **100% occ** | **`21.55 GB/s`** (**`1.987×` over `v0`**, `0 B` `probs` HBM) |
| 14 | `14_dequant_gemv_int4` | [Walkthrough](14_dequant_gemv_int4/WALKTHROUGH.md) · [Code](14_dequant_gemv_int4/kernel.cu) | 1-Thread/Row $\to$ Warp/Row Coalesced $\to$ `8 KiB` SMEM `x` + `uint4` (`32w`) | `33` regs, `8 KiB` SMEM, **100% occ** (`12 blk/SM = 48w`) | **`20.30 GB/s`** (**`5.2×` over `v0`**, **`3.60×` faster than `cuBLAS` FP16!**) |

---

## Cross-Cutting `sm_86` Optimization Patterns Across the Curriculum

1. **128-Bit Vectorized Memory Transactions (`LDG.E.128` / `STG.E.128` / `LDS.128`)**:
   Used in Labs `01, 03, 04, 05, 06, 07, 08, 09, 10, 11, 12, 13, 14` via `float4` (4× FP32 or 8× FP16) and `uint4` (32× INT4) — always paired with pointer alignment checks (`(uintptr_t(ptr) & 15) == 0`) and clean scalar tails.
2. **Associative Online Monoids + Warp Shuffles (`__shfl_down_sync` / `__shfl_xor_sync`)**:
   - Scalar sum (`03`, `06`, `14`)
   - Online Softmax / Log-Sum-Exp `(m, d)` (`04`, `11`, `12`, `13`)
   - Chan's Parallel Welford `(mean, m2, count)` (`05`)
3. **Exploiting `sm_86`'s `100 KiB` Shared Memory / SM for `1R + 1W` Fusion**:
   Caching `4–16 KiB` hidden rows in SRAM (`04` Attn, `05` LayerNorm, `06` RMSNorm, `10` RoPE `cos/sin`, `14` GEMV `x`) eliminates second global memory passes while keeping **100% warp occupancy (`48` warps/SM)**!
4. **Bank-Conflict Elimination (`+1` / `+8` Padding vs Zero-Overhead XOR Swizzling)**:
   Introduced in `02_transpose` (`c ^ r`), used with `+1` pad on `Ps[32][33]` in `11_flash_attention`, and scaled to 16-byte chunk XOR swizzling (`chunk ^ (row & 7)`) for conflict-free `ldmatrix.trans` + `cp.async` in `09_gemm_fp16_tc`.
5. **Respecting `sm_86` Register & Stack-Frame Cliffs (`make ptx`)**:
   - `<= 40` regs/thread $\implies$ `48` warps/SM (**100% occupancy**) for memory-bound kernels.
   - `<= 128` regs/thread (`__launch_bounds__(256, 2)`) $\implies$ `2` blocks of `256` threads/SM (`16` warps/SM, `65,536` regs/SM) for heavy `128×128`-tile GEMM kernels (`08` `v3`/`v4`, `09` `v1`/`v2`).
   - Compile-time loop bounds on register arrays (`11` `v1` vs `v0`, `12` `v1` vs `v2`) prevent `ptxas` from spilling register arrays into local stack frames (`lmem`).

---

## Running & Profiling Solutions

```bash
# Calibrate live clocks, D2D bandwidth, and cuBLAS baselines
make probe

# Run all versions of a single reference solution
make run P=09_gemm_fp16_tc SOL=1 ARGS="--all-versions"

# Inspect registers, SMEM, spills, and SASS instructions of a solution
make ptx P=09_gemm_fp16_tc SOL=1

# Compile and verify all 14 reference solutions end-to-end
make test-solutions
```
