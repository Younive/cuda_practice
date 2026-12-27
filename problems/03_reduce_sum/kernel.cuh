#pragma once
#include <cstddef>

int reduce_sum_num_versions();
const char* reduce_sum_version_name(int version);
void launch_reduce_sum(const float* x, float* out, size_t n, int version);
