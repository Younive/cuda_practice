#include "kernel.cuh"
#include "cuda_utils.cuh"
#include <cfloat>

int softmax_num_versions() { return 3; }

const char* softmax_version_name(int version) {
    switch (version) {
        case 0: return "v0_safe_3pass";
        case 1: return "v1_online_2pass";
        case 2: return "v2_vec_online_cached";
        default: return "unknown";
    }
}

struct MD {
    float m;
    float d;
};

__device__ __forceinline__ MD md_combine(MD a, MD b) {
    if (a.d == 0.0f) return b;
    if (b.d == 0.0f) return a;
    float m_new = fmaxf(a.m, b.m);
    float d_new = a.d * expf(a.m - m_new) + b.d * expf(b.m - m_new);
    return {m_new, d_new};
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_down_sync(0xffffffff, v, off));
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ MD warp_reduce_md(MD v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        MD other;
        other.m = __shfl_down_sync(0xffffffff, v.m, off);
        other.d = __shfl_down_sync(0xffffffff, v.d, off);
        v = md_combine(v, other);
    }
    return v;
}

__global__ void softmax_v0_kernel(const float* __restrict__ x, float* __restrict__ y, int R, int C) {
    int r = blockIdx.x;
    if (r >= R) return;
    const float* xr = x + static_cast<size_t>(r) * C;
    float* yr = y + static_cast<size_t>(r) * C;

    __shared__ float smem[32];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int nwarps = blockDim.x >> 5;

    // Pass 1: max
    float local_max = -FLT_MAX;
    for (int c = tid; c < C; c += blockDim.x) local_max = fmaxf(local_max, xr[c]);
    local_max = warp_reduce_max(local_max);
    if (lane == 0) smem[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float val = (lane < nwarps) ? smem[lane] : -FLT_MAX;
        val = warp_reduce_max(val);
        if (lane == 0) smem[0] = val;
    }
    __syncthreads();
    float row_max = smem[0];

    // Pass 2: sum exp
    float local_sum = 0.0f;
    for (int c = tid; c < C; c += blockDim.x) local_sum += expf(xr[c] - row_max);
    local_sum = warp_reduce_sum(local_sum);
    if (lane == 0) smem[wid] = local_sum;
    __syncthreads();
    if (wid == 0) {
        float val = (lane < nwarps) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) smem[0] = val;
    }
    __syncthreads();
    float inv_sum = 1.0f / smem[0];

    // Pass 3: normalize
    for (int c = tid; c < C; c += blockDim.x) yr[c] = expf(xr[c] - row_max) * inv_sum;
}

__global__ void softmax_v1_online_kernel(const float* __restrict__ x, float* __restrict__ y, int R, int C) {
    int r = blockIdx.x;
    if (r >= R) return;
    const float* xr = x + static_cast<size_t>(r) * C;
    float* yr = y + static_cast<size_t>(r) * C;

    __shared__ MD smem[32];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int nwarps = blockDim.x >> 5;

    // Pass 1: online (m, d)
    MD local = {-FLT_MAX, 0.0f};
    for (int c = tid; c < C; c += blockDim.x) {
        MD elem = {xr[c], 1.0f};
        local = md_combine(local, elem);
    }
    local = warp_reduce_md(local);
    if (lane == 0) smem[wid] = local;
    __syncthreads();
    if (wid == 0) {
        MD val = (lane < nwarps) ? smem[lane] : MD{-FLT_MAX, 0.0f};
        val = warp_reduce_md(val);
        if (lane == 0) smem[0] = val;
    }
    __syncthreads();
    float row_max = smem[0].m;
    float inv_sum = 1.0f / smem[0].d;

    // Pass 2: normalize
    for (int c = tid; c < C; c += blockDim.x) yr[c] = expf(xr[c] - row_max) * inv_sum;
}

// v2: SMEM-cached 1-pass for C <= 4096, float4 vectorized online 2-pass for large C
__global__ void softmax_v2_cached_kernel(const float* __restrict__ x, float* __restrict__ y, int R, int C) {
    extern __shared__ float row_cache[];
    int r = blockIdx.x;
    if (r >= R) return;
    const float* xr = x + static_cast<size_t>(r) * C;
    float* yr = y + static_cast<size_t>(r) * C;

    __shared__ MD smem[32];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int nwarps = blockDim.x >> 5;

    MD local = {-FLT_MAX, 0.0f};
    for (int c = tid; c < C; c += blockDim.x) {
        float v = xr[c];
        row_cache[c] = v;
        local = md_combine(local, MD{v, 1.0f});
    }
    local = warp_reduce_md(local);
    if (lane == 0) smem[wid] = local;
    __syncthreads();
    if (wid == 0) {
        MD val = (lane < nwarps) ? smem[lane] : MD{-FLT_MAX, 0.0f};
        val = warp_reduce_md(val);
        if (lane == 0) smem[0] = val;
    }
    __syncthreads();
    float row_max = smem[0].m;
    float inv_sum = 1.0f / smem[0].d;

    for (int c = tid; c < C; c += blockDim.x) {
        yr[c] = expf(row_cache[c] - row_max) * inv_sum;
    }
}

__global__ void softmax_v2_vec_online_kernel(const float* __restrict__ x, float* __restrict__ y, int R, int C) {
    int r = blockIdx.x;
    if (r >= R) return;
    const float* xr = x + static_cast<size_t>(r) * C;
    float* yr = y + static_cast<size_t>(r) * C;

    __shared__ MD smem[32];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int nwarps = blockDim.x >> 5;

    bool aligned = ((reinterpret_cast<uintptr_t>(xr) & 15) == 0) &&
                   ((reinterpret_cast<uintptr_t>(yr) & 15) == 0);
    int c4 = aligned ? (C / 4) : 0;

    MD local = {-FLT_MAX, 0.0f};
    if (c4 > 0) {
        const float4* xr4 = reinterpret_cast<const float4*>(xr);
        for (int i = tid; i < c4; i += blockDim.x) {
            float4 v = xr4[i];
            float m4 = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
            float d4 = expf(v.x - m4) + expf(v.y - m4) + expf(v.z - m4) + expf(v.w - m4);
            local = md_combine(local, MD{m4, d4});
        }
    }
    for (int c = c4 * 4 + tid; c < C; c += blockDim.x) {
        local = md_combine(local, MD{xr[c], 1.0f});
    }

    local = warp_reduce_md(local);
    if (lane == 0) smem[wid] = local;
    __syncthreads();
    if (wid == 0) {
        MD val = (lane < nwarps) ? smem[lane] : MD{-FLT_MAX, 0.0f};
        val = warp_reduce_md(val);
        if (lane == 0) smem[0] = val;
    }
    __syncthreads();
    float row_max = smem[0].m;
    float inv_sum = 1.0f / smem[0].d;

    if (c4 > 0) {
        const float4* xr4 = reinterpret_cast<const float4*>(xr);
        float4* yr4 = reinterpret_cast<float4*>(yr);
        for (int i = tid; i < c4; i += blockDim.x) {
            float4 v = xr4[i];
            float4 o;
            o.x = expf(v.x - row_max) * inv_sum;
            o.y = expf(v.y - row_max) * inv_sum;
            o.z = expf(v.z - row_max) * inv_sum;
            o.w = expf(v.w - row_max) * inv_sum;
            yr4[i] = o;
        }
    }
    for (int c = c4 * 4 + tid; c < C; c += blockDim.x) {
        yr[c] = expf(xr[c] - row_max) * inv_sum;
    }
}

void launch_softmax(const float* x, float* y, int R, int C, int version) {
    const int threads = 256;
    if (version == 0) {
        softmax_v0_kernel<<<R, threads>>>(x, y, R, C);
    } else if (version == 1) {
        softmax_v1_online_kernel<<<R, threads>>>(x, y, R, C);
    } else if (version == 2) {
        if (C <= 4096) {
            softmax_v2_cached_kernel<<<R, threads, C * sizeof(float)>>>(x, y, R, C);
        } else {
            softmax_v2_vec_online_kernel<<<R, threads>>>(x, y, R, C);
        }
    } else {
        fprintf(stderr, "Unknown version %d\n", version);
        std::exit(EXIT_FAILURE);
    }
}
