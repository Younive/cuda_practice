#include "kernel.cuh"
#include "cuda_utils.cuh"

int layernorm_num_versions() { return 3; }

const char* layernorm_version_name(int version) {
    switch (version) {
        case 0: return "v0_2pass_mean_var";
        case 1: return "v1_welford_online";
        case 2: return "v2_vec_welford_cached";
        default: return "unknown";
    }
}

struct WelfordState {
    float mean;
    float m2;
    int count;
};

__device__ __forceinline__ WelfordState welford_update(WelfordState s, float x) {
    s.count += 1;
    float delta = x - s.mean;
    s.mean += delta / static_cast<float>(s.count);
    float delta2 = x - s.mean;
    s.m2 += delta * delta2;
    return s;
}

__device__ __forceinline__ WelfordState welford_combine(WelfordState a, WelfordState b) {
    if (b.count == 0) return a;
    if (a.count == 0) return b;
    int count = a.count + b.count;
    float delta = b.mean - a.mean;
    float frac_b = static_cast<float>(b.count) / static_cast<float>(count);
    float mean = a.mean + delta * frac_b;
    float m2 = a.m2 + b.m2 + delta * delta * static_cast<float>(a.count) * frac_b;
    return {mean, m2, count};
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ WelfordState warp_reduce_welford(WelfordState s) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        WelfordState other;
        other.mean = __shfl_down_sync(0xffffffff, s.mean, off);
        other.m2 = __shfl_down_sync(0xffffffff, s.m2, off);
        other.count = __shfl_down_sync(0xffffffff, s.count, off);
        s = welford_combine(s, other);
    }
    return s;
}

__global__ void layernorm_v0_kernel(const float* __restrict__ x,
                                    const float* __restrict__ gamma,
                                    const float* __restrict__ beta,
                                    float* __restrict__ y,
                                    int R, int D, float eps) {
    int r = blockIdx.x;
    if (r >= R) return;
    const float* xr = x + static_cast<size_t>(r) * D;
    float* yr = y + static_cast<size_t>(r) * D;

    __shared__ float smem[32];
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, nwarps = blockDim.x >> 5;

    float sum = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) sum += xr[d];
    sum = warp_reduce_sum(sum);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float val = (lane < nwarps) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) smem[0] = val / D;
    }
    __syncthreads();
    float mean = smem[0];

    float var_sum = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float diff = xr[d] - mean;
        var_sum += diff * diff;
    }
    var_sum = warp_reduce_sum(var_sum);
    if (lane == 0) smem[wid] = var_sum;
    __syncthreads();
    if (wid == 0) {
        float val = (lane < nwarps) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) smem[0] = rsqrtf(val / D + eps);
    }
    __syncthreads();
    float inv_std = smem[0];

    for (int d = tid; d < D; d += blockDim.x) {
        yr[d] = (xr[d] - mean) * inv_std * gamma[d] + beta[d];
    }
}

__global__ void layernorm_v1_welford_kernel(const float* __restrict__ x,
                                            const float* __restrict__ gamma,
                                            const float* __restrict__ beta,
                                            float* __restrict__ y,
                                            int R, int D, float eps) {
    int r = blockIdx.x;
    if (r >= R) return;
    const float* xr = x + static_cast<size_t>(r) * D;
    float* yr = y + static_cast<size_t>(r) * D;

    __shared__ WelfordState smem[32];
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, nwarps = blockDim.x >> 5;

    WelfordState s = {0.0f, 0.0f, 0};
    for (int d = tid; d < D; d += blockDim.x) s = welford_update(s, xr[d]);
    s = warp_reduce_welford(s);
    if (lane == 0) smem[wid] = s;
    __syncthreads();
    if (wid == 0) {
        WelfordState val = (lane < nwarps) ? smem[lane] : WelfordState{0.0f, 0.0f, 0};
        val = warp_reduce_welford(val);
        if (lane == 0) smem[0] = val;
    }
    __syncthreads();
    float mean = smem[0].mean;
    float inv_std = rsqrtf(smem[0].m2 / static_cast<float>(D) + eps);

    for (int d = tid; d < D; d += blockDim.x) {
        yr[d] = (xr[d] - mean) * inv_std * gamma[d] + beta[d];
    }
}

__global__ void layernorm_v2_cached_kernel(const float* __restrict__ x,
                                           const float* __restrict__ gamma,
                                           const float* __restrict__ beta,
                                           float* __restrict__ y,
                                           int R, int D, float eps) {
    extern __shared__ float row_cache[];
    int r = blockIdx.x;
    if (r >= R) return;
    const float* xr = x + static_cast<size_t>(r) * D;
    float* yr = y + static_cast<size_t>(r) * D;

    __shared__ WelfordState smem[32];
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, nwarps = blockDim.x >> 5;

    bool vec4 = ((D & 3) == 0) &&
                ((reinterpret_cast<uintptr_t>(xr) & 15) == 0) &&
                ((reinterpret_cast<uintptr_t>(yr) & 15) == 0);

    WelfordState s = {0.0f, 0.0f, 0};
    if (vec4) {
        int d4 = D / 4;
        const float4* xr4 = reinterpret_cast<const float4*>(xr);
        float4* cache4 = reinterpret_cast<float4*>(row_cache);
        for (int i = tid; i < d4; i += blockDim.x) {
            float4 v = xr4[i];
            cache4[i] = v;
            s = welford_update(s, v.x);
            s = welford_update(s, v.y);
            s = welford_update(s, v.z);
            s = welford_update(s, v.w);
        }
    } else {
        for (int d = tid; d < D; d += blockDim.x) {
            float v = xr[d];
            row_cache[d] = v;
            s = welford_update(s, v);
        }
    }

    s = warp_reduce_welford(s);
    if (lane == 0) smem[wid] = s;
    __syncthreads();
    if (wid == 0) {
        WelfordState val = (lane < nwarps) ? smem[lane] : WelfordState{0.0f, 0.0f, 0};
        val = warp_reduce_welford(val);
        if (lane == 0) smem[0] = val;
    }
    __syncthreads();
    float mean = smem[0].mean;
    float inv_std = rsqrtf(smem[0].m2 / static_cast<float>(D) + eps);

    if (vec4) {
        int d4 = D / 4;
        const float4* cache4 = reinterpret_cast<const float4*>(row_cache);
        const float4* g4 = reinterpret_cast<const float4*>(gamma);
        const float4* b4 = reinterpret_cast<const float4*>(beta);
        float4* yr4 = reinterpret_cast<float4*>(yr);
        for (int i = tid; i < d4; i += blockDim.x) {
            float4 v = cache4[i];
            float4 g = g4[i];
            float4 b = b4[i];
            float4 o;
            o.x = (v.x - mean) * inv_std * g.x + b.x;
            o.y = (v.y - mean) * inv_std * g.y + b.y;
            o.z = (v.z - mean) * inv_std * g.z + b.z;
            o.w = (v.w - mean) * inv_std * g.w + b.w;
            yr4[i] = o;
        }
    } else {
        for (int d = tid; d < D; d += blockDim.x) {
            yr[d] = (row_cache[d] - mean) * inv_std * gamma[d] + beta[d];
        }
    }
}

void launch_layernorm(const float* x, const float* gamma, const float* beta,
                      float* y, int R, int D, float eps, int version) {
    const int threads = 256;
    if (version == 0) {
        layernorm_v0_kernel<<<R, threads>>>(x, gamma, beta, y, R, D, eps);
    } else if (version == 1) {
        layernorm_v1_welford_kernel<<<R, threads>>>(x, gamma, beta, y, R, D, eps);
    } else if (version == 2) {
        if (D <= 8192) {
            layernorm_v2_cached_kernel<<<R, threads, D * sizeof(float)>>>(x, gamma, beta, y, R, D, eps);
        } else {
            layernorm_v1_welford_kernel<<<R, threads>>>(x, gamma, beta, y, R, D, eps);
        }
    } else {
        fprintf(stderr, "Unknown version %d\n", version);
        std::exit(EXIT_FAILURE);
    }
}
