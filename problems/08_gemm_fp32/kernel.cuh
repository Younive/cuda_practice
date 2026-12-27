#pragma once

int gemm_fp32_num_versions();
const char* gemm_fp32_version_name(int version);
void launch_gemm_fp32(const float* A, const float* B, float* C, int M, int N, int K, int version);
