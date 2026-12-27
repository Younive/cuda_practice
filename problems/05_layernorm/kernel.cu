#include "kernel.cuh"
#include "cuda_utils.cuh"

int layernorm_num_versions() { return 3; }

const char* layernorm_version_name(int version) {
    switch (version) {
        case 0: return "v0_2pass_mean_var";
        case 1: return "v1_welford_online";
        case 2: return "v2_vec_welford_cached";
        default: return "unknown";
    }
}

// TODO(v0): 2-pass LayerNorm (mean -> variance -> normalize)
// TODO(v1): Single-pass parallel Welford with warp/block combine
// TODO(v2): float4 vectorized Welford + SMEM caching of the row

void launch_layernorm(const float* x, const float* gamma, const float* beta,
                      float* y, int R, int D, float eps, int version) {
    (void)x; (void)gamma; (void)beta; (void)y; (void)R; (void)D; (void)eps; (void)version;
    // TODO: dispatch based on `version` (0..2)
}
