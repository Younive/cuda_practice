#include "kernel.cuh"
#include "cuda_utils.cuh"

int cross_entropy_num_versions() { return 3; }

const char* cross_entropy_version_name(int version) {
    switch (version) {
        case 0: return "v0_2pass_safe_lse";
        case 1: return "v1_1pass_online_lse";
        case 2: return "v2_1pass_float4_online_lse";
        default: return "unknown";
    }
}

// TODO(v0): 2-pass safe log-sum-exp cross-entropy
// TODO(v1): 1-pass online (m, d) log-sum-exp cross-entropy
// TODO(v2): 1-pass float4 vectorized online log-sum-exp cross-entropy

void launch_fused_cross_entropy(const float* logits, const int32_t* targets,
                                float* losses, int M, int V, int version) {
    (void)logits; (void)targets; (void)losses; (void)M; (void)V; (void)version;
    // TODO: dispatch based on `version` (0..2)
}
