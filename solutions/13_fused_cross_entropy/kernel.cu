#include "kernel.cuh"
#include "cuda_utils.cuh"
#include <cfloat>

int cross_entropy_num_versions() { return 3; }

const char* cross_entropy_version_name(int version) {
    switch (version) {
        case 0: return "v0_2pass_safe_lse";
        case 1: return "v1_1pass_online_lse";
        case 2: return "v2_1pass_float4_online_lse";
        default: return "unknown";
    }
}

struct MD { float m; float d; };

__device__ __forceinline__ MD md_combine(MD a, MD b) {
    if (a.d == 0.0f) return b;
    if (b.d == 0.0f) return a;
    float m_new = fmaxf(a.m, b.m);
    float d_new = a.d * expf(a.m - m_new) + b.d * expf(b.m - m_new);
    return {m_new, d_new};
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, off));
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ MD warp_md(MD v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        MD o;
        o.m = __shfl_down_sync(0xffffffff, v.m, off);
        o.d = __shfl_down_sync(0xffffffff, v.d, off);
        v = md_combine(v, o);
    }
    return v;
}

__global__ void ce_v0_kernel(const float* __restrict__ logits,
                             const int32_t* __restrict__ targets,
                             float* __restrict__ losses, int M, int V) {
    int r = blockIdx.x;
    if (r >= M) return;
    int t = targets[r];
    if (t < 0 || t >= V) {
        if (threadIdx.x == 0) losses[r] = 0.0f;
        return;
    }

    const float* row = logits + static_cast<size_t>(r) * V;
    __shared__ float smem[32];
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, nwarps = blockDim.x >> 5;

    float lm = -FLT_MAX;
    for (int v = tid; v < V; v += blockDim.x) lm = fmaxf(lm, row[v]);
    lm = warp_max(lm);
    if (lane == 0) smem[wid] = lm;
    __syncthreads();
    if (wid == 0) {
        float val = (lane < nwarps) ? smem[lane] : -FLT_MAX;
        val = warp_max(val);
        if (lane == 0) smem[0] = val;
    }
    __syncthreads();
    float row_max = smem[0];

    float ls = 0.0f;
    for (int v = tid; v < V; v += blockDim.x) ls += expf(row[v] - row_max);
    ls = warp_sum(ls);
    if (lane == 0) smem[wid] = ls;
    __syncthreads();
    if (wid == 0) {
        float val = (lane < nwarps) ? smem[lane] : 0.0f;
        val = warp_sum(val);
        if (lane == 0) losses[r] = logf(val) + row_max - row[t];
    }
}

__global__ void ce_v1_online_kernel(const float* __restrict__ logits,
                                    const int32_t* __restrict__ targets,
                                    float* __restrict__ losses, int M, int V) {
    int r = blockIdx.x;
    if (r >= M) return;
    int t = targets[r];
    if (t < 0 || t >= V) {
        if (threadIdx.x == 0) losses[r] = 0.0f;
        return;
    }

    const float* row = logits + static_cast<size_t>(r) * V;
    __shared__ MD smem[32];
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, nwarps = blockDim.x >> 5;

    MD local = {-FLT_MAX, 0.0f};
    for (int v = tid; v < V; v += blockDim.x) {
        local = md_combine(local, MD{row[v], 1.0f});
    }
    local = warp_md(local);
    if (lane == 0) smem[wid] = local;
    __syncthreads();
    if (wid == 0) {
        MD val = (lane < nwarps) ? smem[lane] : MD{-FLT_MAX, 0.0f};
        val = warp_md(val);
        if (lane == 0) losses[r] = logf(val.d) + val.m - row[t];
    }
}

__global__ void ce_v2_float4_online_kernel(const float* __restrict__ logits,
                                           const int32_t* __restrict__ targets,
                                           float* __restrict__ losses, int M, int V) {
    int r = blockIdx.x;
    if (r >= M) return;
    int t = targets[r];
    if (t < 0 || t >= V) {
        if (threadIdx.x == 0) losses[r] = 0.0f;
        return;
    }

    const float* row = logits + static_cast<size_t>(r) * V;
    __shared__ MD smem[32];
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, nwarps = blockDim.x >> 5;

    bool aligned = ((reinterpret_cast<uintptr_t>(row) & 15) == 0);
    int v4 = aligned ? (V / 4) : 0;

    MD local = {-FLT_MAX, 0.0f};
    if (v4 > 0) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (int i = tid; i < v4; i += blockDim.x) {
            float4 x = row4[i];
            float m4 = fmaxf(fmaxf(x.x, x.y), fmaxf(x.z, x.w));
            float d4 = expf(x.x - m4) + expf(x.y - m4) + expf(x.z - m4) + expf(x.w - m4);
            local = md_combine(local, MD{m4, d4});
        }
    }
    for (int v = v4 * 4 + tid; v < V; v += blockDim.x) {
        local = md_combine(local, MD{row[v], 1.0f});
    }

    local = warp_md(local);
    if (lane == 0) smem[wid] = local;
    __syncthreads();
    if (wid == 0) {
        MD val = (lane < nwarps) ? smem[lane] : MD{-FLT_MAX, 0.0f};
        val = warp_md(val);
        if (lane == 0) losses[r] = logf(val.d) + val.m - row[t];
    }
}

void launch_fused_cross_entropy(const float* logits, const int32_t* targets,
                                float* losses, int M, int V, int version) {
    const int threads = 256;
    if (version == 0) {
        ce_v0_kernel<<<M, threads>>>(logits, targets, losses, M, V);
    } else if (version == 1) {
        ce_v1_online_kernel<<<M, threads>>>(logits, targets, losses, M, V);
    } else if (version == 2) {
        ce_v2_float4_online_kernel<<<M, threads>>>(logits, targets, losses, M, V);
    } else {
        fprintf(stderr, "Unknown version %d\n", version);
        std::exit(EXIT_FAILURE);
    }
}
