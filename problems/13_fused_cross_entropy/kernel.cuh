#pragma once
#include <cstdint>

int cross_entropy_num_versions();
const char* cross_entropy_version_name(int version);

// logits: [M, V], targets: [M] (-100 = ignore), losses: [M]
void launch_fused_cross_entropy(const float* logits, const int32_t* targets,
                                float* losses, int M, int V, int version);
