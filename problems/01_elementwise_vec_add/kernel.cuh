#pragma once
#include <cstddef>

int vec_add_num_versions();
const char* vec_add_version_name(int version);
void launch_vec_add(const float* A, const float* B, float* C, size_t n, int version);
