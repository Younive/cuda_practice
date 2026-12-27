#pragma once
#include <cstddef>

int flash_dec_num_versions();
const char* flash_dec_version_name(int version);

// Returns scratch workspace size in bytes needed for split-K partial buffers
size_t flash_decoding_workspace_bytes(int B, int H_q, int S_kv, int D);

// Q: [B, H_q, D], K_cache/V_cache: [B, H_kv, S_kv, D], O: [B, H_q, D]
void launch_flash_decoding(const float* Q, const float* K_cache, const float* V_cache,
                           float* O, void* workspace,
                           int B, int H_q, int H_kv, int S_kv, int D, int version);
