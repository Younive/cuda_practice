#pragma once

int softmax_num_versions();
const char* softmax_version_name(int version);
void launch_softmax(const float* x, float* y, int R, int C, int version);
