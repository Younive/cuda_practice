#include "kernel.cuh"
#include "cuda_utils.cuh"
#include <cfloat>

int flash_dec_num_versions() { return 3; }

const char* flash_dec_version_name(int version) {
    switch (version) {
        case 0: return "v0_naive_1blk_per_qhead";
        case 1: return "v1_flash_decoding_splitk";
        case 2: return "v2_gqa_shared_kv_float4";
        default: return "unknown";
    }
}

size_t flash_decoding_workspace_bytes(int B, int H_q, int S_kv, int D) {
    (void)S_kv;
    const int max_splits = 32;
    size_t bh = static_cast<size_t>(B) * H_q;
    return bh * max_splits * (static_cast<size_t>(D) + 2) * sizeof(float);
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

// v0: 1 block (128 threads, 4 warps) per (b, h_q), each warp computes dot products over stride 4 tokens
__global__ void flash_dec_v0_kernel(const float* __restrict__ Q,
                                    const float* __restrict__ K,
                                    const float* __restrict__ V,
                                    float* __restrict__ O,
                                    int H_q, int H_kv, int S_kv, int D, float scale) {
    int bh = blockIdx.x;
    int b = bh / H_q;
    int hq = bh % H_q;
    int hkv = hq / (H_q / H_kv);

    const float* q = Q + static_cast<size_t>(bh) * D;
    const float* kh = K + (static_cast<size_t>(b) * H_kv + hkv) * S_kv * D;
    const float* vh = V + (static_cast<size_t>(b) * H_kv + hkv) * S_kv * D;
    float* o = O + static_cast<size_t>(bh) * D;

    extern __shared__ float smem[];
    float* sq = smem; // [D]
    for (int d = threadIdx.x; d < D; d += blockDim.x) sq[d] = q[d];
    __syncthreads();

    // 1 warp (32 threads) processes the whole sequence cooperatively along D
    int lane = threadIdx.x; // blockDim.x == 32
    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float acc[4] = {0, 0, 0, 0}; // supports up to D = 128 (4 floats/lane)
    int elems_per_lane = D / 32;

    for (int t = 0; t < S_kv; ++t) {
        const float* kt = kh + static_cast<size_t>(t) * D;
        const float* vt = vh + static_cast<size_t>(t) * D;
        float partial_dot = 0.0f;
        for (int e = 0; e < elems_per_lane; ++e) {
            int d = lane + e * 32;
            partial_dot = fmaf(sq[d], kt[d], partial_dot);
        }
        float score = warp_sum(partial_dot) * scale;

        float m_new = fmaxf(m_i, score);
        float alpha = (m_i > -FLT_MAX * 0.5f) ? expf(m_i - m_new) : 0.0f;
        float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        for (int e = 0; e < elems_per_lane; ++e) {
            int d = lane + e * 32;
            acc[e] = acc[e] * alpha + p * vt[d];
        }
        m_i = m_new;
    }

    float inv_l = 1.0f / l_i;
    for (int e = 0; e < elems_per_lane; ++e) {
        int d = lane + e * 32;
        o[d] = acc[e] * inv_l;
    }
}

// v1 Stage 1: Split-K per (b, h_q, split) -> 1 warp per block (32 threads)
__global__ void flash_dec_v1_split_kernel(const float* __restrict__ Q,
                                          const float* __restrict__ K,
                                          const float* __restrict__ V,
                                          float* __restrict__ part_O,
                                          float* __restrict__ part_m,
                                          float* __restrict__ part_l,
                                          int H_q, int H_kv, int S_kv, int D,
                                          int num_splits, float scale) {
    int split = blockIdx.x;
    int bh = blockIdx.y;
    int b = bh / H_q;
    int hq = bh % H_q;
    int hkv = hq / (H_q / H_kv);

    int chunk = (S_kv + num_splits - 1) / num_splits;
    int t_start = split * chunk;
    int t_end = min(t_start + chunk, S_kv);

    int lane = threadIdx.x; // 0..31
    int out_idx = bh * num_splits + split;
    if (t_start >= t_end) {
        if (lane == 0) {
            part_m[out_idx] = -FLT_MAX;
            part_l[out_idx] = 0.0f;
        }
        for (int d = lane; d < D; d += 32) part_O[static_cast<size_t>(out_idx) * D + d] = 0.0f;
        return;
    }

    const float* q = Q + static_cast<size_t>(bh) * D;
    const float* kh = K + (static_cast<size_t>(b) * H_kv + hkv) * S_kv * D;
    const float* vh = V + (static_cast<size_t>(b) * H_kv + hkv) * S_kv * D;

    int elems_per_lane = D / 32;
    float q_reg[4];
    float acc[4] = {0, 0, 0, 0};
    for (int e = 0; e < elems_per_lane; ++e) q_reg[e] = q[lane + e * 32];

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    for (int t = t_start; t < t_end; ++t) {
        const float* kt = kh + static_cast<size_t>(t) * D;
        const float* vt = vh + static_cast<size_t>(t) * D;
        float dot = 0.0f;
        for (int e = 0; e < elems_per_lane; ++e) dot = fmaf(q_reg[e], kt[lane + e * 32], dot);
        float score = warp_sum(dot) * scale;

        float m_new = fmaxf(m_i, score);
        float alpha = (m_i > -FLT_MAX * 0.5f) ? expf(m_i - m_new) : 0.0f;
        float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        for (int e = 0; e < elems_per_lane; ++e) acc[e] = acc[e] * alpha + p * vt[lane + e * 32];
        m_i = m_new;
    }

    if (lane == 0) {
        part_m[out_idx] = m_i;
        part_l[out_idx] = l_i;
    }
    for (int e = 0; e < elems_per_lane; ++e) {
        part_O[static_cast<size_t>(out_idx) * D + lane + e * 32] = acc[e];
    }
}

// v2 Stage 1: GQA-aware Split-K + float4 loads!
// Block (split, h_kv, b) loads K/V ONCE and updates all `group_size = H_q / H_kv` query heads!
__global__ void flash_dec_v2_gqa_split_kernel(const float* __restrict__ Q,
                                              const float* __restrict__ K,
                                              const float* __restrict__ V,
                                              float* __restrict__ part_O,
                                              float* __restrict__ part_m,
                                              float* __restrict__ part_l,
                                              int H_q, int H_kv, int S_kv, int D,
                                              int num_splits, float scale) {
    int split = blockIdx.x;
    int hkv = blockIdx.y;
    int b = blockIdx.z;
    int group = H_q / H_kv; // up to 8 supported in registers

    int chunk = (S_kv + num_splits - 1) / num_splits;
    int t_start = split * chunk;
    int t_end = min(t_start + chunk, S_kv);

    int lane = threadIdx.x; // 0..31
    int d4_total = D / 4;   // 16 for D=64, 32 for D=128
    bool active = (lane < d4_total);

    if (t_start >= t_end) {
        for (int g = 0; g < group; ++g) {
            int bh = b * H_q + hkv * group + g;
            int out_idx = bh * num_splits + split;
            if (lane == 0) {
                part_m[out_idx] = -FLT_MAX;
                part_l[out_idx] = 0.0f;
            }
            for (int d = lane; d < D; d += 32) part_O[static_cast<size_t>(out_idx) * D + d] = 0.0f;
        }
        return;
    }

    constexpr int MAX_G = 8;
    float4 q_reg[MAX_G];
    float4 acc[MAX_G];
    float m_i[MAX_G];
    float l_i[MAX_G];

    for (int g = 0; g < group; ++g) {
        int bh = b * H_q + hkv * group + g;
        const float4* q4 = reinterpret_cast<const float4*>(Q + static_cast<size_t>(bh) * D);
        q_reg[g] = active ? q4[lane] : make_float4(0, 0, 0, 0);
        acc[g] = make_float4(0, 0, 0, 0);
        m_i[g] = -FLT_MAX;
        l_i[g] = 0.0f;
    }

    const float* kh = K + (static_cast<size_t>(b) * H_kv + hkv) * S_kv * D;
    const float* vh = V + (static_cast<size_t>(b) * H_kv + hkv) * S_kv * D;

    for (int t = t_start; t < t_end; ++t) {
        const float4* k4 = reinterpret_cast<const float4*>(kh + static_cast<size_t>(t) * D);
        const float4* v4 = reinterpret_cast<const float4*>(vh + static_cast<size_t>(t) * D);
        float4 kv = active ? k4[lane] : make_float4(0, 0, 0, 0);
        float4 vv = active ? v4[lane] : make_float4(0, 0, 0, 0);

        #pragma unroll
        for (int g = 0; g < group; ++g) {
            float dot = q_reg[g].x * kv.x + q_reg[g].y * kv.y +
                        q_reg[g].z * kv.z + q_reg[g].w * kv.w;
            float score = warp_sum(dot) * scale;
            float m_new = fmaxf(m_i[g], score);
            float alpha = (m_i[g] > -FLT_MAX * 0.5f) ? expf(m_i[g] - m_new) : 0.0f;
            float p = expf(score - m_new);
            l_i[g] = l_i[g] * alpha + p;
            acc[g].x = acc[g].x * alpha + p * vv.x;
            acc[g].y = acc[g].y * alpha + p * vv.y;
            acc[g].z = acc[g].z * alpha + p * vv.z;
            acc[g].w = acc[g].w * alpha + p * vv.w;
            m_i[g] = m_new;
        }
    }

    for (int g = 0; g < group; ++g) {
        int bh = b * H_q + hkv * group + g;
        int out_idx = bh * num_splits + split;
        if (lane == 0) {
            part_m[out_idx] = m_i[g];
            part_l[out_idx] = l_i[g];
        }
        if (active) {
            float4* po4 = reinterpret_cast<float4*>(part_O + static_cast<size_t>(out_idx) * D);
            po4[lane] = acc[g];
        }
    }
}

// Stage 2: Merge splits across [0, num_splits) for each (b, h_q)
__global__ void flash_dec_reduce_splits_kernel(const float* __restrict__ part_O,
                                               const float* __restrict__ part_m,
                                               const float* __restrict__ part_l,
                                               float* __restrict__ O,
                                               int D, int num_splits) {
    int bh = blockIdx.x;
    int d = threadIdx.x; // blockDim.x == D (64 or 128)
    if (d >= D) return;

    float m_global = -FLT_MAX;
    for (int s = 0; s < num_splits; ++s) {
        m_global = fmaxf(m_global, part_m[bh * num_splits + s]);
    }

    float l_global = 0.0f;
    float o_acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        int idx = bh * num_splits + s;
        float ls = part_l[idx];
        if (ls > 0.0f) {
            float w = expf(part_m[idx] - m_global);
            l_global += ls * w;
            o_acc = fmaf(part_O[static_cast<size_t>(idx) * D + d], w, o_acc);
        }
    }
    O[static_cast<size_t>(bh) * D + d] = o_acc / l_global;
}

void launch_flash_decoding(const float* Q, const float* K_cache, const float* V_cache,
                           float* O, void* workspace,
                           int B, int H_q, int H_kv, int S_kv, int D, int version) {
    float scale = 1.0f / sqrtf(static_cast<float>(D));
    int BH = B * H_q;

    if (version == 0) {
        flash_dec_v0_kernel<<<BH, 32, D * sizeof(float)>>>(Q, K_cache, V_cache, O, H_q, H_kv, S_kv, D, scale);
    } else if (version == 1 || version == 2) {
        int num_splits = 32;
        if (S_kv < 64) num_splits = 4;
        float* part_O = static_cast<float*>(workspace);
        float* part_m = part_O + static_cast<size_t>(BH) * num_splits * D;
        float* part_l = part_m + static_cast<size_t>(BH) * num_splits;

        if (version == 1) {
            dim3 grid(num_splits, BH);
            flash_dec_v1_split_kernel<<<grid, 32>>>(
                Q, K_cache, V_cache, part_O, part_m, part_l, H_q, H_kv, S_kv, D, num_splits, scale);
        } else {
            dim3 grid(num_splits, H_kv, B);
            flash_dec_v2_gqa_split_kernel<<<grid, 32>>>(
                Q, K_cache, V_cache, part_O, part_m, part_l, H_q, H_kv, S_kv, D, num_splits, scale);
        }
        flash_dec_reduce_splits_kernel<<<BH, D>>>(part_O, part_m, part_l, O, D, num_splits);
    } else {
        fprintf(stderr, "Unknown version %d\n", version);
        std::exit(EXIT_FAILURE);
    }
}
