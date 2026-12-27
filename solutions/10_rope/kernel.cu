#include "kernel.cuh"
#include "cuda_utils.cuh"

int rope_num_versions() { return 3; }

const char* rope_version_name(int version) {
    switch (version) {
        case 0: return "v0_separate_scalar";
        case 1: return "v1_fused_qk_smem_cs";
        case 2: return "v2_fused_qk_float4";
        default: return "unknown";
    }
}

__global__ void rope_v0_single_kernel(float* __restrict__ X,
                                      const float* __restrict__ cos_t,
                                      const float* __restrict__ sin_t,
                                      int B, int S, int H, int D) {
    int half = D / 2;
    size_t total_pairs = static_cast<size_t>(B) * S * H * half;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) return;

    int i = static_cast<int>(idx % half);
    size_t head_idx = idx / half;
    int s = static_cast<int>((head_idx / H) % S);

    float c = cos_t[static_cast<size_t>(s) * half + i];
    float sn = sin_t[static_cast<size_t>(s) * half + i];

    size_t base = head_idx * D;
    float x0 = X[base + i];
    float x1 = X[base + i + half];
    X[base + i] = x0 * c - x1 * sn;
    X[base + i + half] = x1 * c + x0 * sn;
}

__global__ void rope_v1_fused_kernel(float* __restrict__ Q, float* __restrict__ K,
                                     const float* __restrict__ cos_t,
                                     const float* __restrict__ sin_t,
                                     int S, int H_q, int H_kv, int D) {
    extern __shared__ float smem[];
    int half = D / 2;
    float* s_cos = smem;
    float* s_sin = smem + half;

    int token_idx = blockIdx.x; // 0 .. B*S - 1
    int s = token_idx % S;

    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        s_cos[i] = cos_t[static_cast<size_t>(s) * half + i];
        s_sin[i] = sin_t[static_cast<size_t>(s) * half + i];
    }
    __syncthreads();

    int total_heads = H_q + H_kv;
    int total_pairs = total_heads * half;
    for (int p = threadIdx.x; p < total_pairs; p += blockDim.x) {
        int h = p / half;
        int i = p % half;
        float c = s_cos[i];
        float sn = s_sin[i];
        float* ptr;
        if (h < H_q) {
            ptr = Q + (static_cast<size_t>(token_idx) * H_q + h) * D;
        } else {
            ptr = K + (static_cast<size_t>(token_idx) * H_kv + (h - H_q)) * D;
        }
        float x0 = ptr[i];
        float x1 = ptr[i + half];
        ptr[i] = x0 * c - x1 * sn;
        ptr[i + half] = x1 * c + x0 * sn;
    }
}

__global__ void rope_v2_fused_float4_kernel(float* __restrict__ Q, float* __restrict__ K,
                                            const float* __restrict__ cos_t,
                                            const float* __restrict__ sin_t,
                                            int S, int H_q, int H_kv, int D) {
    extern __shared__ float smem[];
    int half = D / 2;
    int half4 = half / 4;
    float4* s_cos4 = reinterpret_cast<float4*>(smem);
    float4* s_sin4 = reinterpret_cast<float4*>(smem + half);

    int token_idx = blockIdx.x;
    int s = token_idx % S;
    const float4* g_cos4 = reinterpret_cast<const float4*>(cos_t + static_cast<size_t>(s) * half);
    const float4* g_sin4 = reinterpret_cast<const float4*>(sin_t + static_cast<size_t>(s) * half);

    for (int i = threadIdx.x; i < half4; i += blockDim.x) {
        s_cos4[i] = g_cos4[i];
        s_sin4[i] = g_sin4[i];
    }
    __syncthreads();

    int total_heads = H_q + H_kv;
    int total_vec = total_heads * half4;
    for (int p = threadIdx.x; p < total_vec; p += blockDim.x) {
        int h = p / half4;
        int i4 = p % half4;
        float4 c = s_cos4[i4];
        float4 sn = s_sin4[i4];
        float* ptr = (h < H_q)
                         ? (Q + (static_cast<size_t>(token_idx) * H_q + h) * D)
                         : (K + (static_cast<size_t>(token_idx) * H_kv + (h - H_q)) * D);
        float4* ptr0 = reinterpret_cast<float4*>(ptr);
        float4* ptr1 = reinterpret_cast<float4*>(ptr + half);
        float4 x0 = ptr0[i4];
        float4 x1 = ptr1[i4];
        float4 o0 = make_float4(x0.x * c.x - x1.x * sn.x, x0.y * c.y - x1.y * sn.y,
                                x0.z * c.z - x1.z * sn.z, x0.w * c.w - x1.w * sn.w);
        float4 o1 = make_float4(x1.x * c.x + x0.x * sn.x, x1.y * c.y + x0.y * sn.y,
                                x1.z * c.z + x0.z * sn.z, x1.w * c.w + x0.w * sn.w);
        ptr0[i4] = o0;
        ptr1[i4] = o1;
    }
}

void launch_rope(float* Q, float* K, const float* cos_table, const float* sin_table,
                 int B, int S, int H_q, int H_kv, int D, int version) {
    const int threads = 256;
    if (version == 0) {
        size_t q_pairs = static_cast<size_t>(B) * S * H_q * (D / 2);
        size_t k_pairs = static_cast<size_t>(B) * S * H_kv * (D / 2);
        rope_v0_single_kernel<<<(q_pairs + threads - 1) / threads, threads>>>(Q, cos_table, sin_table, B, S, H_q, D);
        rope_v0_single_kernel<<<(k_pairs + threads - 1) / threads, threads>>>(K, cos_table, sin_table, B, S, H_kv, D);
    } else if (version == 1) {
        rope_v1_fused_kernel<<<B * S, threads, D * sizeof(float)>>>(Q, K, cos_table, sin_table, S, H_q, H_kv, D);
    } else if (version == 2) {
        if ((D % 8) == 0) {
            rope_v2_fused_float4_kernel<<<B * S, threads, D * sizeof(float)>>>(Q, K, cos_table, sin_table, S, H_q, H_kv, D);
        } else {
            rope_v1_fused_kernel<<<B * S, threads, D * sizeof(float)>>>(Q, K, cos_table, sin_table, S, H_q, H_kv, D);
        }
    } else {
        fprintf(stderr, "Unknown version %d\n", version);
        std::exit(EXIT_FAILURE);
    }
}
