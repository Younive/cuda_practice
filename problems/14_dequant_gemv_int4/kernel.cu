#include "kernel.cuh"
#include "cuda_utils.cuh"

int dequant_gemv_num_versions() { return 3; }

const char* dequant_gemv_version_name(int version) {
    switch (version) {
        case 0: return "v0_scalar_1thread_per_row";
        case 1: return "v1_warp_per_row_coalesced";
        case 2: return "v2_smem_x_uint4_32w";
        default: return "unknown";
    }
}

// TODO(v0): 1 thread per output row n (uncoalesced baseline)
// TODO(v1): 1 warp per output row n (coalesced uint32_t loads + warp shuffle)
// TODO(v2): 4 warps/block sharing SMEM x + uint4 (32 weights/load, 1 scale/zero lookup!)

void launch_dequant_gemv_int4(const __half* x, const uint32_t* W_packed,
                              const __half* scales, const __half* zeros,
                              __half* y, int K, int N, int version) {
    (void)x; (void)W_packed; (void)scales; (void)zeros; (void)y; (void)K; (void)N; (void)version;
    // TODO: dispatch based on `version` (0..2)
}
