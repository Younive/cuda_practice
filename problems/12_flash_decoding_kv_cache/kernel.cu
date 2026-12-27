#include "kernel.cuh"
#include "cuda_utils.cuh"

int flash_dec_num_versions() { return 3; }

const char* flash_dec_version_name(int version) {
    switch (version) {
        case 0: return "v0_naive_1blk_per_qhead";
        case 1: return "v1_flash_decoding_splitk";
        case 2: return "v2_gqa_shared_kv_float4";
        default: return "unknown";
    }
}

size_t flash_decoding_workspace_bytes(int B, int H_q, int S_kv, int D) {
    (void)S_kv;
    const int max_splits = 32;
    // Partial O: [B, H_q, max_splits, D] + Partial m, l: 2 * [B, H_q, max_splits]
    size_t bh = static_cast<size_t>(B) * H_q;
    return bh * max_splits * (static_cast<size_t>(D) + 2) * sizeof(float);
}

// TODO(v0): 1 block per (b, h_q) decode attention
// TODO(v1): 2-stage Split-K FlashDecoding (Stage 1 partial m,l,O -> Stage 2 LSE combine)
// TODO(v2): GQA-aware Split-K reading each KV head once for all H_q/H_kv query heads + float4

void launch_flash_decoding(const float* Q, const float* K_cache, const float* V_cache,
                           float* O, void* workspace,
                           int B, int H_q, int H_kv, int S_kv, int D, int version) {
    (void)Q; (void)K_cache; (void)V_cache; (void)O; (void)workspace;
    (void)B; (void)H_q; (void)H_kv; (void)S_kv; (void)D; (void)version;
    // TODO: dispatch based on `version` (0..2)
}
