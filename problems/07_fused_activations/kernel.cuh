#pragma once
#include <cstddef>

int fused_act_num_versions();
const char* fused_act_version_name(int version);

// out[i] = silu(gate[i]) * up[i], tmp is optional scratch of size n for unfused v0
void launch_swiglu(const float* gate, const float* up, float* out, float* tmp, size_t n, int version);

// out[r, c] = gelu_tanh(x[r, c] + bias[c])
void launch_bias_gelu(const float* x, const float* bias, float* out, int R, int D, int version);
