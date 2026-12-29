# Walkthrough & Solution Explanation — 09 FP16 Tensor Core GEMM (`wmma` $\to$ PTX `mma.sync` + `ldmatrix` + `cp.async`)

Reference implementation: [`solutions/09_gemm_fp16_tc/kernel.cu`](kernel.cu)
Harness & verification: [`problems/09_gemm_fp16_tc/main.cu`](../../problems/09_gemm_fp16_tc/main.cu)

---

## 1. Problem & `sm_86` Tensor Core Roofline

Compute mixed-precision row-major FP16 GEMM with **FP32 accumulation** and FP16 output:
$$C[M, N] = \text{fp16}\!\Big(\text{fp32}(A[M, K]) \times \text{fp32}(B[K, N])\Big)$$
verified and benchmarked against **`cublasGemmEx`** (`CUDA_R_16F`, `CUBLAS_COMPUTE_32F`, `CUBLAS_GEMM_DEFAULT_TENSOR_OP`).

### `sm_86` 3rd-Gen Tensor Core Architecture Note
On consumer Ampere GA10x (`sm_86`, RTX 3050 Ti Laptop, 20 SMs):
- **FP32 CUDA Cores**: `128` FMA/clk/SM (`5.30–10.75 TFLOP/s`)
- **FP16 Tensor Cores with FP32 Accumulate (`HMMA.16816.F32`)**: **`256` FMA/clk/SM** (`10.60–21.50 TFLOP/s`, **$2\times$ FP32 peak**; note A100 `sm_80` runs at $2\times$ higher per-SM rate, while `sm_86` reserves $4\times$ rate for FP16 accumulate `HMMA.16816.F16`).
- At $4096^3$ (`137.44 GFLOP`, `96 MiB` total HBM footprint), arithmetic intensity is **`1,365 FLOP/byte`** — deeply Tensor-Core compute-bound once data delivery (`GMEM -> SMEM -> RF`) keeps up with `HMMA`!

---

## 2. Version-by-Version Optimization Ladder

### `v0_wmma_16x16x16` — High-Level `nvcuda::wmma` Baseline
```cpp
wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
wmma::fill_fragment(c_frag, 0.0f);

for (int k = 0; k < K; k += 16) {
    wmma::load_matrix_sync(a_frag, A + static_cast<size_t>(row) * K + k, K);
    wmma::load_matrix_sync(b_frag, B + static_cast<size_t>(k) * N + col, N);
    wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
}
```
- **What it teaches**: Warp-collective `16×16×16` fragments and staging `float` accumulators through `__shared__ float smem_out[4][256]` to convert down to `__half` cleanly with bounds checks (`160×144×80`).
- **Why it runs at only `0.22 TFLOP/s` (`20×` slower than `v1`!)**:
  `wmma::load_matrix_sync` loads `16×16` tiles **directly from global memory into registers (`LDG.E:40`)** with **zero shared-memory tiling**! Every warp re-fetches `A` and `B` from L2/GDDR6 independently, starving the Tensor Cores completely.

### `v1_ptx_mma_ldmatrix` — Direct Ampere PTX `mma.sync.m16n8k16` + `ldmatrix` (`BM=128, BN=128, BK=32`)
Drops `wmma`'s opaque fragment layout in favor of Ampere's native warp-level Tensor Core ISA:

1. **Tile Hierarchy (`BM=128, BN=128, BK=32`, `256` threads = `8` warps arranged `4 × 2`)**:
   - Each warp owns a **`32 × 64` output tile** = `2` (`M`-tiles of 16) $\times$ `8` (`N`-tiles of 8) = **`16` `m16n8k16` tiles** (`64` FP32 accumulator registers/thread).
   - Every `BK = 32` outer step runs **2 inner `K`-substeps of `16`**, issuing $2 \times 16 = \mathbf{32\text{ }\texttt{HMMA.16816.F32}}$ instructions per warp!

2. **Hardware Matrix Load (`ldmatrix.sync.aligned.m8n8.x4`, SASS `LDSM`)**:
   - **`A` (`16×16` row-major)**: `ldmatrix.sync.aligned.m8n8.x4.shared.b16` loads four `8×8` FP16 submatrices from SMEM and distributes them across all 32 lanes into `4` 32-bit registers (`fragA[wm][0..3]`) in the exact lane order expected by `mma.sync`!
   - **`B` (`16×16` row-major in SMEM, needed as two `16×8` col-major operands by `mma.row.col`)**: **`ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16`** (`LDSM.16.MT88.4`) **transposes `8×8` FP16 matrices in hardware during the SMEM read**! Four `ldmatrix_x4_trans` calls load `64` columns of `B` (`8` `16×8` `B` operands).

3. **Direct Register-to-Global `__half2` Epilogue (Zero Epilogue SMEM!)**:
   Because PTX `m16n8k16` documents the exact register-to-coordinate mapping:
   $$g = \lfloor \text{lane} / 4 \rfloor \in [0, 7], \qquad t = \text{lane} \bmod 4 \in [0, 3]$$
   - `(d0, d1)` $\to$ row `g`, cols `(2t, 2t + 1)`
   - `(d2, d3)` $\to$ row `g + 8`, cols `(2t, 2t + 1)`
   Each lane packs `(d0, d1)` and `(d2, d3)` directly with `__floats2half2_rn` and writes coalesced 32-bit `__half2`s straight to global `C` without needing SMEM staging!

4. **`+8` Half Padding (`AS_STRIDE = 40`, `BS_STRIDE = 136`)**:
   Why `+8` `__half`s (`16` bytes = `4` banks) instead of `+1`? Because `float4` (`16`-byte) loads/stores require **16-byte row alignment**! With stride `40` halfs (`80` bytes = `20` banks), rows `0..7` of an `8×8` `ldmatrix` start at banks `(20 * r) % 32 = {0, 20, 8, 28, 16, 4, 24, 12}` — **8 completely disjoint 4-bank groups $\implies$ 0 bank conflicts**!

### `v2_ptx_mma_cp_async_swizzle` — Double-Buffered `cp.async` + XOR-Swizzled `Bs` + `__launch_bounds__(256, 2)`
`v2` upgrades `v1` with three production CUTLASS/CuTe techniques:
1. **Asynchronous Global-to-Shared Pipeline (`cp.async.cg.shared.global`, SASS `LDGSTS.E.BYPASS.128`)**:
   Double-buffers `As[2][128][40]` (`20 KiB`) + `Bs[2][32][128]` (`16 KiB`) = **`36 KiB` total SMEM** (fitting inside `48 KiB` default SMEM/block without even needing `cudaFuncSetAttribute`, AND allowing $2 \times 36\text{ KiB} = 72\text{ KiB} \le 100\text{ KiB}$ SMEM/SM!).
2. **Zero-Padding XOR Swizzle on `Bs[2][32][128]`**:
   Each row of `128` halfs (`256` bytes) consists of `16` 16-byte chunks (`bc_chunk in 0..15`). Storing and `ldmatrix.trans`-loading chunk `bc_chunk` at physical slot:
   $$\text{swz\_chunk} = \text{bc\_chunk} \oplus (\text{row} \mathbin{\&} 7)$$
   permutes the 8 rows of every `8×8` `ldmatrix` across all 8 16-byte bank groups with **zero padding bytes**!
3. **Defeating the `sm_86` `128`-Register Occupancy Cliff**:
   ```cpp
   __global__ void __launch_bounds__(256, 2)
   hgemm_v2_cp_async_swizzle_kernel(...)
   ```
   Without `__launch_bounds__(256, 2)`, double-buffered loop state can nudge `ptxas` to `~130` registers/thread, dropping occupancy from **2 blocks/SM (16 warps)** down to **1 block/SM (8 warps)**! Pinning `(256 threads, min 2 blocks/SM)` forces `ptxas` to pack the kernel into **exactly `128` registers/thread (`2 × 256 × 128 = 65,536` regs/SM — 100% of the physical register file!) with `0` bytes of register spills**!

---

## 3. `sm_86` Micro-Architecture, Occupancy & SASS Analysis

| Kernel Version | Regs / Thread | Static SMEM | Spills | Block Size | Blocks / SM | Active Warps / SM | Key Tensor Core & Memory SASS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `hgemm_v0_wmma_kernel` | 40 | 4,096 B | 0 B | 128 (4w) | 12 | 48 / 48 (100%) | `LDG.E:40`, `HMMA.16816.F32:10` |
| `hgemm_v1_ptx_mma_kernel` | 106 | 18,944 B | 0 B | 256 (8w) | **2** | 16 / 48 (33.3%) | `LDG.E.128:4`, `LDSM.16.M88.4:4`, `LDSM.16.MT88.4:8`, `HMMA.16816.F32:32` |
| `hgemm_v2_cp_async_swizzle_kernel` | **128** | 36,864 B | **0 B** | 256 (8w) | **2** | 16 / 48 (33.3%) | `LDGSTS.E.BYPASS.128:8`, `LDSM.16.M88.4:4`, `LDSM.16.MT88.4:8`, `HMMA.16816.F32:32` |

- Look at `v2`'s inner loop SASS: **`0` `LDG` instructions** (100% replaced by `8` `LDGSTS.E.BYPASS.128` direct L2-to-SMEM async copies), `12` hardware `LDSM` matrix loads (`4` normal + `8` transpose), and `32` `HMMA.16816.F32` instructions per tile!

---

## 4. Live RTX 3050 Ti Benchmark Results

| Version | Edge Tests (`128..512`, incl. `160×144×80`) | `2048³` Median (`TFLOP/s`, `% cuBLAS`) | `4096³` Median (`TFLOP/s`, `% cuBLAS`) | `2048³` Speedup vs `v0` |
| :--- | :---: | :---: | :---: | :---: |
| `v0_wmma_16x16x16` | PASS (`max_err = 0.0`) | `76.748 ms` (`0.22 TFLOP/s`, `12.7%`) | `847.817 ms` (`0.16 TFLOP/s`, `3.3%`) | `1.0×` |
| `v1_ptx_mma_ldmatrix` | PASS (`max_err = 0.0`) | **`3.754 ms` (`4.58 TFLOP/s`, `126.8%`)** | `46.329 ms` (`2.97 TFLOP/s`, `60.2%`) | **`20.4×`** |
| `v2_ptx_mma_cp_async_swizzle` | PASS (`max_err = 0.0`) | **`3.798 ms` (`4.52 TFLOP/s`, `109.1%`)** | **`44.410 ms` (`3.09 TFLOP/s`, `60.1%`)** | **`20.2×` (`27.4×` @ 4096)** |

- **Bitwise exactness (`max_abs = 0.000e+00`!)**: Across all four verification shapes (`128×128×64`, `160×144×80`, `256×256×128`, `512×512×256`), `v0`, `v1`, and `v2` match `cublasGemmEx` (`CUBLAS_COMPUTE_32F`) with **zero difference (`0.000e+00`)** because both execute the exact same `HMMA.16816.F32` hardware instructions!
- **Why does `v1`/`v2` match/beat `cuBLAS` at `2048³` (`4.58 TFLOP/s`, `2×` faster than FP32 SGEMM `2.28 TFLOP/s`!) yet sit at `60%` of `cuBLAS` at `4096³`?**
  Look at the RTX 3050 Ti's **`2 MiB` L2 cache**:
  - At `2048³`, one row of `16` output CTAs (`blockIdx.y` fixed, `blockIdx.x = 0..15`) reuses a `128 × 2048` strip of `A` (`512 KiB`), while `B` is `8 MiB`. L2 hit rates remain high in standard raster grid order.
  - At `4096³` (`32 × 32 = 1024` CTAs), raster order sweeps `blockIdx.x = 0..31` across all `4096` columns of `B` (`32 MiB >> 2 MiB L2`!) before advancing `blockIdx.y`, thrashing L2 on `B`! `cuBLAS` adds **2D CTA L2 swizzling** (grouping CTAs into `8 × N` super-columns so concurrent waves reuse both `A` and `B` strips inside the 2 MiB L2) — especially decisive when DRAM bandwidth is throttled to `20.5 GB/s`!

---

## 5. Key Takeaways & Commands

1. **Always stage Tensor Core operands through Shared Memory**: Moving from global-direct `wmma` (`v0`) to SMEM-tiled `ldmatrix` + `mma.sync` (`v1`) gives a **`20×–27×` speedup**.
2. **`ldmatrix.trans` (`LDSM.16.MT88.4`)** transposes row-major `B` tiles in hardware on the fly, eliminating software transpose instructions.
3. **Use `__launch_bounds__(256, 2)`** on `128×128` double-buffered `sm_86` kernels to lock register usage at `128` regs/thread (`65,536` regs/SM = 2 blocks/SM) with zero spills.

```bash
make run P=09_gemm_fp16_tc SOL=1 ARGS="--all-versions"
make ptx P=09_gemm_fp16_tc SOL=1
```
