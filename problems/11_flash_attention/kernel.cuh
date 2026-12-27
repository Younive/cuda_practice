#pragma once

int flash_attn_num_versions();
const char* flash_attn_version_name(int version);

// Q, K, V, O: [B, H, N, D] row-major FP32 (D = 64)
void launch_flash_attention(const float* Q, const float* K, const float* V, float* O,
                            int B, int H, int N, int D, bool causal, int version);
