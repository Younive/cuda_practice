#include "kernel.cuh"
#include "cuda_utils.cuh"

int vec_add_num_versions() { return 3; }

const char* vec_add_version_name(int version) {
    switch (version) {
        case 0: return "v0_naive_scalar";
        case 1: return "v1_grid_stride";
        case 2: return "v2_float4_vec";
        default: return "unknown";
    }
}

// TODO(v0): Implement naive 1-element-per-thread vector add kernel
// TODO(v1): Implement grid-stride loop vector add kernel
// TODO(v2): Implement float4 vectorized vector add kernel with safe tail handling

void launch_vec_add(const float* A, const float* B, float* C, size_t n, int version) {
    (void)A; (void)B; (void)C; (void)n; (void)version;
    // TODO: dispatch based on `version` (0, 1, 2)
}
