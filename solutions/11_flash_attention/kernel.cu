#include "kernel.cuh"
#include "cuda_utils.cuh"
#include <cfloat>

int flash_attn_num_versions() { return 2; }

const char* flash_attn_version_name(int version) {
    switch (version) {
        case 0: return "v0_sram_tiled_1thread_per_row";
        case 1: return "v1_fa2_warp_coop_causal_skip";
        default: return "unknown";
    }
}

// v0: Clear educational SRAM-tiled FlashAttention (Br=32, Bc=32, D=64, 32 threads/block)
__global__ void flash_attn_v0_kernel(const float* __restrict__ Q,
                                     const float* __restrict__ K,
                                     const float* __restrict__ V,
                                     float* __restrict__ O,
                                     int N, int D, float scale, bool causal) {
    constexpr int Br = 32, Bc = 32, MAX_D = 64;
    __shared__ float Qs[Br][MAX_D];
    __shared__ float Ks[Bc][MAX_D];
    __shared__ float Vs[Bc][MAX_D];

    int bh = blockIdx.y;
    int q_start = blockIdx.x * Br;
    int tx = threadIdx.x; // 0..Br-1
    int q_row = q_start + tx;

    size_t head_off = static_cast<size_t>(bh) * N * D;
    const float* Qh = Q + head_off;
    const float* Kh = K + head_off;
    const float* Vh = V + head_off;
    float* Oh = O + head_off;

    for (int d = 0; d < D; ++d) {
        Qs[tx][d] = (q_row < N) ? Qh[q_row * D + d] : 0.0f;
    }

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float o_reg[MAX_D];
    for (int d = 0; d < D; ++d) o_reg[d] = 0.0f;

    int kv_limit = causal ? min(N, q_start + Br) : N;
    for (int kv_start = 0; kv_start < kv_limit; kv_start += Bc) {
        int kv_row = kv_start + tx;
        for (int d = 0; d < D; ++d) {
            Ks[tx][d] = (kv_row < N) ? Kh[kv_row * D + d] : 0.0f;
            Vs[tx][d] = (kv_row < N) ? Vh[kv_row * D + d] : 0.0f;
        }
        __syncthreads();

        if (q_row < N) {
            float scores[Bc];
            float m_tile = -FLT_MAX;
            int tile_len = min(Bc, N - kv_start);
            for (int j = 0; j < tile_len; ++j) {
                int k_idx = kv_start + j;
                if (causal && k_idx > q_row) {
                    scores[j] = -FLT_MAX;
                } else {
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) dot = fmaf(Qs[tx][d], Ks[j][d], dot);
                    scores[j] = dot * scale;
                    m_tile = fmaxf(m_tile, scores[j]);
                }
            }

            if (m_tile > -FLT_MAX * 0.5f) {
                float m_new = fmaxf(m_i, m_tile);
                float alpha = (m_i > -FLT_MAX * 0.5f) ? expf(m_i - m_new) : 0.0f;
                float l_tile = 0.0f;
                for (int j = 0; j < tile_len; ++j) {
                    if (scores[j] > -FLT_MAX * 0.5f) {
                        scores[j] = expf(scores[j] - m_new);
                        l_tile += scores[j];
                    } else {
                        scores[j] = 0.0f;
                    }
                }
                for (int d = 0; d < D; ++d) {
                    float pv = 0.0f;
                    for (int j = 0; j < tile_len; ++j) pv = fmaf(scores[j], Vs[j][d], pv);
                    o_reg[d] = o_reg[d] * alpha + pv;
                }
                l_i = l_i * alpha + l_tile;
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (q_row < N) {
        float inv_l = 1.0f / l_i;
        for (int d = 0; d < D; ++d) Oh[q_row * D + d] = o_reg[d] * inv_l;
    }
}

// v1: FlashAttention-2 warp-cooperative kernel (Br=32, Bc=32, D=64, 128 threads = 4 warps)
__device__ __forceinline__ float warp_allreduce_max(float v) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, m));
    return v;
}

__device__ __forceinline__ float warp_allreduce_sum(float v) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffff, v, m);
    return v;
}

__global__ void flash_attn_v1_fa2_kernel(const float* __restrict__ Q,
                                         const float* __restrict__ K,
                                         const float* __restrict__ V,
                                         float* __restrict__ O,
                                         int N, float scale, bool causal) {
    constexpr int Br = 32, Bc = 32, D = 64;
    constexpr int ROWS_PER_WARP = 8; // 4 warps * 8 rows = 32
    __shared__ float Qs[Br][D];
    __shared__ float Ks[Bc][D];
    __shared__ float Vs[Bc][D];
    __shared__ float Ps[Br][Bc + 1];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    int bh = blockIdx.y;
    int q_start = blockIdx.x * Br;

    size_t head_off = static_cast<size_t>(bh) * N * D;
    const float* Qh = Q + head_off;
    const float* Kh = K + head_off;
    const float* Vh = V + head_off;
    float* Oh = O + head_off;

    // Cooperatively load Qs[32][64] (2048 floats = 512 float4 -> 4 float4/thread)
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        int idx4 = tid + s * 128;
        int r = idx4 / 16;
        int c = (idx4 % 16) * 4;
        if (q_start + r < N) {
            *reinterpret_cast<float4*>(&Qs[r][c]) = *reinterpret_cast<const float4*>(&Qh[(q_start + r) * D + c]);
        } else {
            *reinterpret_cast<float4*>(&Qs[r][c]) = make_float4(0, 0, 0, 0);
        }
    }
    __syncthreads();

    // Per-warp state for its 8 query rows; each lane owns 2 output columns (lane, lane + 32)
    float m_i[ROWS_PER_WARP];
    float l_i[ROWS_PER_WARP];
    float o0[ROWS_PER_WARP];
    float o1[ROWS_PER_WARP];
    #pragma unroll
    for (int rr = 0; rr < ROWS_PER_WARP; ++rr) {
        m_i[rr] = -FLT_MAX;
        l_i[rr] = 0.0f;
        o0[rr] = 0.0f;
        o1[rr] = 0.0f;
    }

    int kv_limit = causal ? min(N, q_start + Br) : N;
    for (int kv_start = 0; kv_start < kv_limit; kv_start += Bc) {
        // Cooperatively load Ks[32][64] and Vs[32][64]
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int idx4 = tid + s * 128;
            int r = idx4 / 16;
            int c = (idx4 % 16) * 4;
            if (kv_start + r < N) {
                *reinterpret_cast<float4*>(&Ks[r][c]) = *reinterpret_cast<const float4*>(&Kh[(kv_start + r) * D + c]);
                *reinterpret_cast<float4*>(&Vs[r][c]) = *reinterpret_cast<const float4*>(&Vh[(kv_start + r) * D + c]);
            } else {
                *reinterpret_cast<float4*>(&Ks[r][c]) = make_float4(0, 0, 0, 0);
                *reinterpret_cast<float4*>(&Vs[r][c]) = make_float4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        int k_idx = kv_start + lane;
        int tile_len = min(Bc, N - kv_start);

        #pragma unroll
        for (int rr = 0; rr < ROWS_PER_WARP; ++rr) {
            int qr = wid * ROWS_PER_WARP + rr;
            int q_idx = q_start + qr;

            // Lane computes Q[qr] . K[lane]
            float score = -FLT_MAX;
            if (q_idx < N && k_idx < N && (!causal || k_idx <= q_idx)) {
                float dot = 0.0f;
                #pragma unroll
                for (int d = 0; d < D; d += 4) {
                    float4 qv = *reinterpret_cast<const float4*>(&Qs[qr][d]);
                    float4 kv = *reinterpret_cast<const float4*>(&Ks[lane][d]);
                    dot = fmaf(qv.x, kv.x, dot);
                    dot = fmaf(qv.y, kv.y, dot);
                    dot = fmaf(qv.z, kv.z, dot);
                    dot = fmaf(qv.w, kv.w, dot);
                }
                score = dot * scale;
            }

            // Pure warp-shuffle online softmax across all 32 keys
            float m_tile = warp_allreduce_max(score);
            float m_new = fmaxf(m_i[rr], m_tile);
            float alpha = (m_i[rr] > -FLT_MAX * 0.5f && m_new > -FLT_MAX * 0.5f)
                              ? expf(m_i[rr] - m_new)
                              : 0.0f;
            float p = (score > -FLT_MAX * 0.5f) ? expf(score - m_new) : 0.0f;
            float l_tile = warp_allreduce_sum(p);

            Ps[qr][lane] = p;
            __syncwarp();

            if (m_new > -FLT_MAX * 0.5f) {
                float pv0 = 0.0f, pv1 = 0.0f;
                for (int j = 0; j < tile_len; ++j) {
                    float pj = Ps[qr][j];
                    pv0 = fmaf(pj, Vs[j][lane], pv0);
                    pv1 = fmaf(pj, Vs[j][lane + 32], pv1);
                }
                o0[rr] = o0[rr] * alpha + pv0;
                o1[rr] = o1[rr] * alpha + pv1;
                l_i[rr] = l_i[rr] * alpha + l_tile;
                m_i[rr] = m_new;
            }
        }
        __syncthreads();
    }

    // Write final normalized O once to GDDR6
    #pragma unroll
    for (int rr = 0; rr < ROWS_PER_WARP; ++rr) {
        int qr = wid * ROWS_PER_WARP + rr;
        int q_idx = q_start + qr;
        if (q_idx < N) {
            float inv_l = 1.0f / l_i[rr];
            Oh[q_idx * D + lane] = o0[rr] * inv_l;
            Oh[q_idx * D + lane + 32] = o1[rr] * inv_l;
        }
    }
}

void launch_flash_attention(const float* Q, const float* K, const float* V, float* O,
                            int B, int H, int N, int D, bool causal, int version) {
    float scale = 1.0f / sqrtf(static_cast<float>(D));
    dim3 grid((N + 31) / 32, B * H);
    if (version == 0) {
        flash_attn_v0_kernel<<<grid, 32>>>(Q, K, V, O, N, D, scale, causal);
    } else if (version == 1 && D == 64) {
        flash_attn_v1_fa2_kernel<<<grid, 128>>>(Q, K, V, O, N, scale, causal);
    } else {
        flash_attn_v0_kernel<<<grid, 32>>>(Q, K, V, O, N, D, scale, causal);
    }
}
