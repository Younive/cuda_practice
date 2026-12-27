#include "kernel.cuh"
#include "cuda_utils.cuh"

int softmax_num_versions() { return 3; }

const char* softmax_version_name(int version) {
    switch (version) {
        case 0: return "v0_safe_3pass";
        case 1: return "v1_online_2pass";
        case 2: return "v2_vec_online_cached";
        default: return "unknown";
    }
}

// TODO(v0): 3-pass block-per-row safe softmax (max -> sum_exp -> normalize)
// TODO(v1): 2-pass Online Softmax with associative (m, d) warp/block combine
// TODO(v2): Vectorized float4 Online Softmax + SMEM/register caching for small C

void launch_softmax(const float* x, float* y, int R, int C, int version) {
    (void)x; (void)y; (void)R; (void)C; (void)version;
    // TODO: dispatch based on `version` (0..2)
}
