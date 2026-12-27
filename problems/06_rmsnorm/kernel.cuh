#pragma once
#include <cuda_fp16.h>

int rmsnorm_num_versions();
const char* rmsnorm_version_name(int version);
void launch_rmsnorm(const __half* x, const __half* w, __half* y,
                    int R, int D, float eps, int version);
