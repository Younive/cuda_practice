#include "kernel.cuh"
#include "cuda_utils.cuh"

int gemm_fp16_num_versions() { return 3; }

const char* gemm_fp16_version_name(int version) {
    switch (version) {
        case 0: return "v0_wmma_16x16x16";
        case 1: return "v1_ptx_mma_ldmatrix";
        case 2: return "v2_ptx_mma_cp_async_swizzle";
        default: return "unknown";
    }
}

// TODO(v0): nvcuda::wmma 16x16x16 FP16->FP32 accum GEMM
// TODO(v1): PTX mma.sync.aligned.m16n8k16 + ldmatrix (BM=128, BN=128, BK=32)
// TODO(v2): Double-buffered cp.async + bank-conflict-free SMEM (XOR swizzle Bs, padded As)

void launch_gemm_fp16_tc(const __half* A, const __half* B, __half* C,
                         int M, int N, int K, int version) {
    (void)A; (void)B; (void)C; (void)M; (void)N; (void)K; (void)version;
    // TODO: dispatch based on `version` (0..2)
}
