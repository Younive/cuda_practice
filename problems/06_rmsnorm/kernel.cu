#include "kernel.cuh"
#include "cuda_utils.cuh"

int rmsnorm_num_versions() { return 3; }

const char* rmsnorm_version_name(int version) {
    switch (version) {
        case 0: return "v0_scalar_fp16";
        case 1: return "v1_half2_vec";
        case 2: return "v2_float4_8x_fp16_cached";
        default: return "unknown";
    }
}

// TODO(v0): Scalar FP16 RMSNorm with FP32 sum-of-squares accumulation
// TODO(v1): half2 vectorized RMSNorm
// TODO(v2): 128-bit float4 (8x FP16) vectorized + SMEM-cached single-pass RMSNorm

void launch_rmsnorm(const __half* x, const __half* w, __half* y,
                    int R, int D, float eps, int version) {
    (void)x; (void)w; (void)y; (void)R; (void)D; (void)eps; (void)version;
    // TODO: dispatch based on `version` (0..2)
}
