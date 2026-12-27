#include "kernel.cuh"
#include "cuda_utils.cuh"

int vec_add_num_versions() { return 3; }

const char* vec_add_version_name(int version) {
    switch (version) {
        case 0: return "v0_naive_scalar";
        case 1: return "v1_grid_stride";
        case 2: return "v2_float4_vec";
        default: return "unknown";
    }
}

__global__ void vec_add_v0_kernel(const float* __restrict__ A,
                                  const float* __restrict__ B,
                                  float* __restrict__ C,
                                  size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        C[idx] = A[idx] + B[idx];
    }
}

__global__ void vec_add_v1_kernel(const float* __restrict__ A,
                                  const float* __restrict__ B,
                                  float* __restrict__ C,
                                  size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        C[i] = A[i] + B[i];
    }
}

__global__ void vec_add_v2_kernel(const float* __restrict__ A,
                                  const float* __restrict__ B,
                                  float* __restrict__ C,
                                  size_t n) {
    size_t n4 = n / 4;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    const float4* A4 = reinterpret_cast<const float4*>(A);
    const float4* B4 = reinterpret_cast<const float4*>(B);
    float4* C4 = reinterpret_cast<float4*>(C);

    for (size_t i = idx; i < n4; i += stride) {
        float4 a = A4[i];
        float4 b = B4[i];
        float4 c;
        c.x = a.x + b.x;
        c.y = a.y + b.y;
        c.z = a.z + b.z;
        c.w = a.w + b.w;
        C4[i] = c;
    }

    // Handle remaining 0..3 tail elements
    size_t tail_start = n4 * 4;
    if (idx < (n - tail_start)) {
        size_t t = tail_start + idx;
        C[t] = A[t] + B[t];
    }
}

void launch_vec_add(const float* A, const float* B, float* C, size_t n, int version) {
    const int threads = 256;
    if (version == 0) {
        int blocks = static_cast<int>((n + threads - 1) / threads);
        vec_add_v0_kernel<<<blocks, threads>>>(A, B, C, n);
    } else if (version == 1) {
        int blocks = std::min(static_cast<int>((n + threads - 1) / threads), 20 * 16);
        vec_add_v1_kernel<<<blocks, threads>>>(A, B, C, n);
    } else if (version == 2) {
        size_t n4 = (n + 3) / 4;
        int blocks = std::min(static_cast<int>((n4 + threads - 1) / threads), 20 * 16);
        if (blocks < 1) blocks = 1;
        vec_add_v2_kernel<<<blocks, threads>>>(A, B, C, n);
    } else {
        fprintf(stderr, "Unknown version %d\n", version);
        std::exit(EXIT_FAILURE);
    }
}
