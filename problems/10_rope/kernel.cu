#include "kernel.cuh"
#include "cuda_utils.cuh"

int rope_num_versions() { return 3; }

const char* rope_version_name(int version) {
    switch (version) {
        case 0: return "v0_separate_scalar";
        case 1: return "v1_fused_qk_smem_cs";
        case 2: return "v2_fused_qk_float4";
        default: return "unknown";
    }
}

// TODO(v0): Separate scalar Q and K RoPE launches
// TODO(v1): Single fused Q+K kernel caching cos/sin[s] in SMEM
// TODO(v2): Vectorized float4 fused Q+K RoPE

void launch_rope(float* Q, float* K, const float* cos_table, const float* sin_table,
                 int B, int S, int H_q, int H_kv, int D, int version) {
    (void)Q; (void)K; (void)cos_table; (void)sin_table;
    (void)B; (void)S; (void)H_q; (void)H_kv; (void)D; (void)version;
    // TODO: dispatch based on `version` (0..2)
}
