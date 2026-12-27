#pragma once
#include <cuda_fp16.h>
#include <cstdint>

constexpr int W4_GROUP_SIZE = 128;

int dequant_gemv_num_versions();
const char* dequant_gemv_version_name(int version);

// x: [K] fp16, W_packed: [N, K/8] uint32, scales/zeros: [N, K/128] fp16, y: [N] fp16
void launch_dequant_gemv_int4(const __half* x, const uint32_t* W_packed,
                              const __half* scales, const __half* zeros,
                              __half* y, int K, int N, int version);
