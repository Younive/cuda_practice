# 09 — FP16 Tensor Core GEMM (`wmma` -> PTX `mma.sync` + `ldmatrix` + `cp.async`)

## Goal
Compute row-major FP16 GEMM `C[M, N] = A[M, K] @ B[K, N]` with **FP32 accumulation** and FP16 output using 3rd-generation Ampere Tensor Cores (`sm_86`), verified and benchmarked against `cublasGemmEx` (`CUBLAS_COMPUTE_32F`, `CUBLAS_GEMM_DEFAULT_TENSOR_OP`).

## Shapes & Memory Budget
- Edge tests: `(128, 128, 64)`, `(256, 256, 128)`, `(512, 512, 256)` (multiples of 16 for Tensor Core tiles; harness also checks non-multiple-of-128 `(160, 144, 80)`)
- Benchmark: `M = N = K = 2048` and `4096` FP16 (`32 MiB` per matrix at 4096, `137.44 GFLOP`)
- Oracle: **`cublasGemmEx`** with `CUBLAS_COMPUTE_32F`

## Optimization Ladder (`--version`)
- **v0**: `nvcuda::wmma` (`16 x 16 x 16` fragments) — simple 1 warp per `16 x 16` output tile (or SMEM-staged warp tiles)
- **v1**: Direct PTX **`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`** + **`ldmatrix.sync.aligned.m8n8.x4`** (`BM=128, BN=128, BK=32`, 8 warps/block)
- **v2**: Double-Buffered SMEM + **`cp.async.cg.shared.global`** + bank-conflict-free SMEM layout (XOR swizzle on `Bs`, +8 pad on `As`)

## Commands
```bash
make run P=09_gemm_fp16_tc ARGS="--version 0"
make run P=09_gemm_fp16_tc ARGS="--all-versions"
make ptx P=09_gemm_fp16_tc
```
