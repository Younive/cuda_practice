# 08 — FP32 Matrix Multiplication (SGEMM Mastery on `sm_86`)

## Goal
Compute row-major FP32 GEMM `C[M, N] = A[M, K] @ B[K, N]` and climb the classic SGEMM optimization ladder toward `cublasSgemm` TFLOP/s on the RTX 3050 Ti.

## Shapes & Memory Budget
- Edge tests: `(64, 64, 64)`, `(129, 131, 67)`, `(513, 257, 129)`
- Benchmark 1: `M = N = K = 2048` (`16 MiB` per matrix, `17.18 GFLOP`)
- Benchmark 2: `M = N = K = 4096` (`64 MiB` per matrix = `192 MiB` total, `137.44 GFLOP`)
- Oracle: **`cublasSgemm`** (verified directly on GPU, plus reported as `% of cuBLAS`)

## Optimization Ladder (`--version`)
- **v0**: Naive (1 output element per thread)
- **v1**: Coalesced global loads + `32 x 32` Shared Memory tiling
- **v2**: 2D Thread Tiling / Register Blocking (`BM=128, BN=128, BK=8, TM=8, TN=8`, 256 threads/block)
- **v3**: Vectorized `float4` loads/stores + Transposed `As[BK][BM]` in SMEM (bank-conflict-free `LDS.128`)
- **v4**: Double-Buffered SMEM + Ampere `cp.async.cg.shared.global` software pipeline (`sm_86`)

## Commands
```bash
make run P=08_gemm_fp32 ARGS="--version 0"
make run P=08_gemm_fp32 ARGS="--all-versions"
make ptx P=08_gemm_fp32
```
