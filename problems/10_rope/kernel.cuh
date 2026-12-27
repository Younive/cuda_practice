#pragma once

int rope_num_versions();
const char* rope_version_name(int version);

// In-place NeoX split-half RoPE on Q[B, S, H_q, D] and K[B, S, H_kv, D]
// cos_table, sin_table have shape [S, D/2]
void launch_rope(float* Q, float* K, const float* cos_table, const float* sin_table,
                 int B, int S, int H_q, int H_kv, int D, int version);
