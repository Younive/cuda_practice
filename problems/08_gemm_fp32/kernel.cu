#include "kernel.cuh"
#include "cuda_utils.cuh"

int gemm_fp32_num_versions() { return 5; }

const char* gemm_fp32_version_name(int version) {
    switch (version) {
        case 0: return "v0_naive";
        case 1: return "v1_smem_32x32";
        case 2: return "v2_reg_block_8x8";
        case 3: return "v3_float4_transposed_As";
        case 4: return "v4_double_buf_cp_async";
        default: return "unknown";
    }
}

// TODO(v0): Naive 1 output/thread SGEMM
// TODO(v1): 32x32 SMEM tiled SGEMM
// TODO(v2): 2D register blocking (BM=128, BN=128, BK=8, TM=8, TN=8)
// TODO(v3): float4 vectorized global/SMEM loads + transposed As
// TODO(v4): Double-buffered SMEM + cp.async pipeline on sm_86

void launch_gemm_fp32(const float* A, const float* B, float* C, int M, int N, int K, int version) {
    (void)A; (void)B; (void)C; (void)M; (void)N; (void)K; (void)version;
    // TODO: dispatch based on `version` (0..4)
}
