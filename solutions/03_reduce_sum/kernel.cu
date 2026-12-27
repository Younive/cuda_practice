#include "kernel.cuh"
#include "cuda_utils.cuh"

int reduce_sum_num_versions() { return 4; }

const char* reduce_sum_version_name(int version) {
    switch (version) {
        case 0: return "v0_smem_interleaved";
        case 1: return "v1_smem_sequential";
        case 2: return "v2_warp_shuffle";
        case 3: return "v3_float4_grid_stride";
        default: return "unknown";
    }
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void reduce_v0_kernel(const float* __restrict__ x, float* __restrict__ out, size_t n) {
    __shared__ float sdata[256];
    int tid = threadIdx.x;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    sdata[tid] = (idx < n) ? x[idx] : 0.0f;
    __syncthreads();

    for (int s = 1; s < blockDim.x; s *= 2) {
        if (tid % (2 * s) == 0) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) atomicAdd(out, sdata[0]);
}

__global__ void reduce_v1_kernel(const float* __restrict__ x, float* __restrict__ out, size_t n) {
    __shared__ float sdata[256];
    int tid = threadIdx.x;
    size_t idx = static_cast<size_t>(blockIdx.x) * (blockDim.x * 2) + tid;
    float sum = 0.0f;
    if (idx < n) sum += x[idx];
    if (idx + blockDim.x < n) sum += x[idx + blockDim.x];
    sdata[tid] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(out, sdata[0]);
}

__global__ void reduce_v2_kernel(const float* __restrict__ x, float* __restrict__ out, size_t n) {
    __shared__ float warp_sums[32];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;
    int num_warps = blockDim.x >> 5;

    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    float sum = 0.0f;
    for (size_t i = idx; i < n; i += stride) {
        sum += x[i];
    }

    sum = warp_reduce_sum(sum);
    if (lane == 0) warp_sums[warp_id] = sum;
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane < num_warps) ? warp_sums[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) atomicAdd(out, val);
    }
}

__global__ void reduce_v3_kernel(const float* __restrict__ x, float* __restrict__ out, size_t n) {
    __shared__ float warp_sums[32];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;
    int num_warps = blockDim.x >> 5;

    size_t n4 = n / 4;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    float sum = 0.0f;
    for (size_t i = idx; i < n4; i += stride) {
        float4 v = x4[i];
        sum += (v.x + v.y) + (v.z + v.w);
    }
    size_t tail_start = n4 * 4;
    if (idx < (n - tail_start)) {
        sum += x[tail_start + idx];
    }

    sum = warp_reduce_sum(sum);
    if (lane == 0) warp_sums[warp_id] = sum;
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane < num_warps) ? warp_sums[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) atomicAdd(out, val);
    }
}

void launch_reduce_sum(const float* x, float* out, size_t n, int version) {
    CUDA_CHECK(cudaMemsetAsync(out, 0, sizeof(float)));
    const int threads = 256;
    if (version == 0) {
        int blocks = static_cast<int>((n + threads - 1) / threads);
        reduce_v0_kernel<<<blocks, threads>>>(x, out, n);
    } else if (version == 1) {
        int blocks = static_cast<int>((n + threads * 2 - 1) / (threads * 2));
        reduce_v1_kernel<<<blocks, threads>>>(x, out, n);
    } else if (version == 2) {
        int blocks = std::min(static_cast<int>((n + threads - 1) / threads), 20 * 16);
        if (blocks < 1) blocks = 1;
        reduce_v2_kernel<<<blocks, threads>>>(x, out, n);
    } else if (version == 3) {
        size_t n4 = (n + 3) / 4;
        int blocks = std::min(static_cast<int>((n4 + threads - 1) / threads), 20 * 16);
        if (blocks < 1) blocks = 1;
        reduce_v3_kernel<<<blocks, threads>>>(x, out, n);
    } else {
        fprintf(stderr, "Unknown version %d\n", version);
        std::exit(EXIT_FAILURE);
    }
}
