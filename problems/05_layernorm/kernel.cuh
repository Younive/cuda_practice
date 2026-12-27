#pragma once

int layernorm_num_versions();
const char* layernorm_version_name(int version);
void launch_layernorm(const float* x, const float* gamma, const float* beta,
                      float* y, int R, int D, float eps, int version);
