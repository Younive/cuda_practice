#include "kernel.cuh"
#include "cuda_utils.cuh"

int flash_attn_num_versions() { return 2; }

const char* flash_attn_version_name(int version) {
    switch (version) {
        case 0: return "v0_sram_tiled_1thread_per_row";
        case 1: return "v1_fa2_warp_coop_causal_skip";
        default: return "unknown";
    }
}

// TODO(v0): Basic SRAM-tiled FlashAttention (Br=32, Bc=32) with online softmax rescaling
// TODO(v1): FlashAttention-2 warp-cooperative kernel with register O accum & causal skip

void launch_flash_attention(const float* Q, const float* K, const float* V, float* O,
                            int B, int H, int N, int D, bool causal, int version) {
    (void)Q; (void)K; (void)V; (void)O;
    (void)B; (void)H; (void)N; (void)D; (void)causal; (void)version;
    // TODO: dispatch based on `version` (0..1)
}
