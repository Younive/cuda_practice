#include "kernel.cuh"
#include "cuda_utils.cuh"

int rmsnorm_num_versions() { return 3; }

const char* rmsnorm_version_name(int version) {
    switch (version) {
        case 0: return "v0_scalar_fp16";
        case 1: return "v1_half2_vec";
        case 2: return "v2_float4_8x_fp16_cached";
        default: return "unknown";
    }
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    __shared__ float smem[32];
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, nwarps = blockDim.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float val = (lane < nwarps) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) smem[0] = val;
    }
    __syncthreads();
    return smem[0];
}

__global__ void rmsnorm_v0_kernel(const __half* __restrict__ x,
                                  const __half* __restrict__ w,
                                  __half* __restrict__ y,
                                  int R, int D, float eps) {
    int r = blockIdx.x;
    if (r >= R) return;
    const __half* xr = x + static_cast<size_t>(r) * D;
    __half* yr = y + static_cast<size_t>(r) * D;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __half2float(xr[d]);
        sq += v * v;
    }
    float total_sq = block_reduce_sum(sq);
    float inv_rms = rsqrtf(total_sq / static_cast<float>(D) + eps);

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __half2float(xr[d]) * inv_rms * __half2float(w[d]);
        yr[d] = __float2half(v);
    }
}

__global__ void rmsnorm_v1_half2_kernel(const __half* __restrict__ x,
                                        const __half* __restrict__ w,
                                        __half* __restrict__ y,
                                        int R, int D, float eps) {
    int r = blockIdx.x;
    if (r >= R) return;
    const __half* xr = x + static_cast<size_t>(r) * D;
    __half* yr = y + static_cast<size_t>(r) * D;

    bool vec2 = ((D & 1) == 0) &&
                ((reinterpret_cast<uintptr_t>(xr) & 3) == 0) &&
                ((reinterpret_cast<uintptr_t>(yr) & 3) == 0);

    float sq = 0.0f;
    if (vec2) {
        int d2 = D / 2;
        const __half2* xr2 = reinterpret_cast<const __half2*>(xr);
        for (int i = threadIdx.x; i < d2; i += blockDim.x) {
            float2 f = __half22float2(xr2[i]);
            sq += f.x * f.x + f.y * f.y;
        }
    } else {
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float v = __half2float(xr[d]);
            sq += v * v;
        }
    }
    float total_sq = block_reduce_sum(sq);
    float inv_rms = rsqrtf(total_sq / static_cast<float>(D) + eps);

    if (vec2) {
        int d2 = D / 2;
        const __half2* xr2 = reinterpret_cast<const __half2*>(xr);
        const __half2* w2 = reinterpret_cast<const __half2*>(w);
        __half2* yr2 = reinterpret_cast<__half2*>(yr);
        for (int i = threadIdx.x; i < d2; i += blockDim.x) {
            float2 f = __half22float2(xr2[i]);
            float2 wf = __half22float2(w2[i]);
            float2 o;
            o.x = f.x * inv_rms * wf.x;
            o.y = f.y * inv_rms * wf.y;
            yr2[i] = __float22half2_rn(o);
        }
    } else {
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            yr[d] = __float2half(__half2float(xr[d]) * inv_rms * __half2float(w[d]));
        }
    }
}

__global__ void rmsnorm_v2_float4_cached_kernel(const __half* __restrict__ x,
                                                const __half* __restrict__ w,
                                                __half* __restrict__ y,
                                                int R, int D, float eps) {
    extern __shared__ __half row_cache[];
    int r = blockIdx.x;
    if (r >= R) return;
    const __half* xr = x + static_cast<size_t>(r) * D;
    __half* yr = y + static_cast<size_t>(r) * D;

    bool vec8 = ((D & 7) == 0) &&
                ((reinterpret_cast<uintptr_t>(xr) & 15) == 0) &&
                ((reinterpret_cast<uintptr_t>(yr) & 15) == 0);

    float sq = 0.0f;
    if (vec8) {
        int d8 = D / 8;
        const float4* xr4 = reinterpret_cast<const float4*>(xr);
        float4* c4 = reinterpret_cast<float4*>(row_cache);
        for (int i = threadIdx.x; i < d8; i += blockDim.x) {
            float4 raw = xr4[i];
            c4[i] = raw;
            const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __half22float2(h2[k]);
                sq += f.x * f.x + f.y * f.y;
            }
        }
    } else {
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            __half h = xr[d];
            row_cache[d] = h;
            float v = __half2float(h);
            sq += v * v;
        }
    }

    float total_sq = block_reduce_sum(sq);
    float inv_rms = rsqrtf(total_sq / static_cast<float>(D) + eps);

    if (vec8) {
        int d8 = D / 8;
        const float4* c4 = reinterpret_cast<const float4*>(row_cache);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* yr4 = reinterpret_cast<float4*>(yr);
        for (int i = threadIdx.x; i < d8; i += blockDim.x) {
            float4 raw_x = c4[i];
            float4 raw_w = w4[i];
            float4 raw_y;
            const __half2* hx = reinterpret_cast<const __half2*>(&raw_x);
            const __half2* hw = reinterpret_cast<const __half2*>(&raw_w);
            __half2* hy = reinterpret_cast<__half2*>(&raw_y);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 fx = __half22float2(hx[k]);
                float2 fw = __half22float2(hw[k]);
                float2 fo;
                fo.x = fx.x * inv_rms * fw.x;
                fo.y = fx.y * inv_rms * fw.y;
                hy[k] = __float22half2_rn(fo);
            }
            yr4[i] = raw_y;
        }
    } else {
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            yr[d] = __float2half(__half2float(row_cache[d]) * inv_rms * __half2float(w[d]));
        }
    }
}

void launch_rmsnorm(const __half* x, const __half* w, __half* y,
                    int R, int D, float eps, int version) {
    const int threads = 256;
    if (version == 0) {
        rmsnorm_v0_kernel<<<R, threads>>>(x, w, y, R, D, eps);
    } else if (version == 1) {
        rmsnorm_v1_half2_kernel<<<R, threads>>>(x, w, y, R, D, eps);
    } else if (version == 2) {
        if (D <= 16384) {
            rmsnorm_v2_float4_cached_kernel<<<R, threads, D * sizeof(__half)>>>(x, w, y, R, D, eps);
        } else {
            rmsnorm_v1_half2_kernel<<<R, threads>>>(x, w, y, R, D, eps);
        }
    } else {
        fprintf(stderr, "Unknown version %d\n", version);
        std::exit(EXIT_FAILURE);
    }
}
