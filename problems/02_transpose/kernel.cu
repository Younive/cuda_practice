#include "kernel.cuh"
#include "cuda_utils.cuh"

int transpose_num_versions() { return 4; }

const char* transpose_version_name(int version) {
    switch (version) {
        case 0: return "v0_naive";
        case 1: return "v1_smem_tiled";
        case 2: return "v2_smem_padded";
        case 3: return "v3_smem_xor_swizzle";
        default: return "unknown";
    }
}

// TODO(v0): Naive transpose
// TODO(v1): 32x32 SMEM tiled transpose (32x8 block)
// TODO(v2): 32x33 padded SMEM tiled transpose (bank-conflict-free)
// TODO(v3): 32x32 XOR-swizzled SMEM tiled transpose (bank-conflict-free, zero padding)

void launch_transpose(const float* A, float* B, int M, int N, int version) {
    (void)A; (void)B; (void)M; (void)N; (void)version;
    // TODO: dispatch based on `version` (0..3)
}
