#include "kernel.cuh"
#include "cuda_utils.cuh"

int reduce_sum_num_versions() { return 4; }

const char* reduce_sum_version_name(int version) {
    switch (version) {
        case 0: return "v0_smem_interleaved";
        case 1: return "v1_smem_sequential";
        case 2: return "v2_warp_shuffle";
        case 3: return "v3_float4_grid_stride";
        default: return "unknown";
    }
}

// TODO(v0..v3): Implement the reduction ladder.
// Reminder: zero `out` (cudaMemsetAsync) before atomicAdd so repeated benchmark runs stay exact.

void launch_reduce_sum(const float* x, float* out, size_t n, int version) {
    (void)x; (void)out; (void)n; (void)version;
    // TODO: dispatch based on `version` (0..3)
}
