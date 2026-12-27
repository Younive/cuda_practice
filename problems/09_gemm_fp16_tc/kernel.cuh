#pragma once
#include <cuda_fp16.h>

int gemm_fp16_num_versions();
const char* gemm_fp16_version_name(int version);
void launch_gemm_fp16_tc(const __half* A, const __half* B, __half* C,
                         int M, int N, int K, int version);
