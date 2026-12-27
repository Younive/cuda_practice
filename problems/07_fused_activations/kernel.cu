#include "kernel.cuh"
#include "cuda_utils.cuh"

int fused_act_num_versions() { return 3; }

const char* fused_act_version_name(int version) {
    switch (version) {
        case 0: return "v0_unfused_scalar";
        case 1: return "v1_fused_scalar";
        case 2: return "v2_fused_float4";
        default: return "unknown";
    }
}

// TODO(v0): Unfused 2-kernel SwiGLU (using tmp) + scalar Bias+GELU
// TODO(v1): Single-kernel fused scalar SwiGLU & Bias+GELU
// TODO(v2): Single-kernel fused float4 vectorized SwiGLU & Bias+GELU with safe tail handling

void launch_swiglu(const float* gate, const float* up, float* out, float* tmp, size_t n, int version) {
    (void)gate; (void)up; (void)out; (void)tmp; (void)n; (void)version;
    // TODO
}

void launch_bias_gelu(const float* x, const float* bias, float* out, int R, int D, int version) {
    (void)x; (void)bias; (void)out; (void)R; (void)D; (void)version;
    // TODO
}
