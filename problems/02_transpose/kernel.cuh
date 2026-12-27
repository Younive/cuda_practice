#pragma once

int transpose_num_versions();
const char* transpose_version_name(int version);
void launch_transpose(const float* A, float* B, int M, int N, int version);
