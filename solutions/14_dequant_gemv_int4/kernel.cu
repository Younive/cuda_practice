#include "kernel.cuh"
#include "cuda_utils.cuh"

int dequant_gemv_num_versions() { return 3; }

const char* dequant_gemv_version_name(int version) {
    switch (version) {
        case 0: return "v0_scalar_1thread_per_row";
        case 1: return "v1_warp_per_row_coalesced";
        case 2: return "v2_smem_x_uint4_32w";
        default: return "unknown";
    }
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    return v;
}

// v0: 1 thread per output row (uncoalesced baseline)
__global__ void w4a16_v0_kernel(const __half* __restrict__ x,
                                const uint32_t* __restrict__ Wp,
                                const __half* __restrict__ scales,
                                const __half* __restrict__ zeros,
                                __half* __restrict__ y, int K, int N) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;

    int k_words = K / 8;
    int num_groups = K / W4_GROUP_SIZE;
    const uint32_t* w_row = Wp + static_cast<size_t>(n) * k_words;
    const __half* s_row = scales + static_cast<size_t>(n) * num_groups;
    const __half* z_row = zeros + static_cast<size_t>(n) * num_groups;

    float acc = 0.0f;
    for (int w = 0; w < k_words; ++w) {
        uint32_t packed = w_row[w];
        int k_base = w * 8;
        int g = k_base / W4_GROUP_SIZE;
        float s = __half2float(s_row[g]);
        float z = __half2float(z_row[g]);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float wv = (static_cast<float>((packed >> (4 * j)) & 0xFu) - z) * s;
            acc = fmaf(wv, __half2float(x[k_base + j]), acc);
        }
    }
    y[n] = __float2half(acc);
}

// v1: 1 warp per output row (coalesced uint32_t loads + warp shuffle)
__global__ void w4a16_v1_warp_kernel(const __half* __restrict__ x,
                                     const uint32_t* __restrict__ Wp,
                                     const __half* __restrict__ scales,
                                     const __half* __restrict__ zeros,
                                     __half* __restrict__ y, int K, int N) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int n = warp_global;
    if (n >= N) return;

    int k_words = K / 8;
    int num_groups = K / W4_GROUP_SIZE;
    const uint32_t* w_row = Wp + static_cast<size_t>(n) * k_words;
    const __half* s_row = scales + static_cast<size_t>(n) * num_groups;
    const __half* z_row = zeros + static_cast<size_t>(n) * num_groups;

    float acc = 0.0f;
    for (int w = lane; w < k_words; w += 32) {
        uint32_t packed = w_row[w];
        int k_base = w * 8;
        int g = k_base / W4_GROUP_SIZE;
        float s = __half2float(s_row[g]);
        float z = __half2float(z_row[g]);

        // Load 8 fp16 activations via float4 (16 bytes)
        float4 raw_x = *reinterpret_cast<const float4*>(&x[k_base]);
        const __half2* hx = reinterpret_cast<const __half2*>(&raw_x);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 xf = __half22float2(hx[p]);
            float w0 = (static_cast<float>((packed >> (8 * p + 0)) & 0xFu) - z) * s;
            float w1 = (static_cast<float>((packed >> (8 * p + 4)) & 0xFu) - z) * s;
            acc = fmaf(w0, xf.x, acc);
            acc = fmaf(w1, xf.y, acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) y[n] = __float2half(acc);
}

// v2: 4 warps/block (4 rows/block), shared-memory cached x, uint4 (128-bit = 32 weights = 1/4 group) loads
__global__ void w4a16_v2_smem_uint4_kernel(const __half* __restrict__ x,
                                           const uint32_t* __restrict__ Wp,
                                           const __half* __restrict__ scales,
                                           const __half* __restrict__ zeros,
                                           __half* __restrict__ y, int K, int N) {
    extern __shared__ __half sx[];
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    // Cooperatively cache x[0..K-1] in SMEM with float4 (8 halfs/load)
    int k8 = K / 8;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float4* sx4 = reinterpret_cast<float4*>(sx);
    for (int i = tid; i < k8; i += blockDim.x) sx4[i] = x4[i];
    __syncthreads();

    int n = blockIdx.x * 4 + wid;
    if (n >= N) return;

    int k_words = K / 8;
    int k_vec4 = k_words / 4; // each uint4 = 4 uint32_t = 32 weights -> all inside ONE 128-weight group!
    int num_groups = K / W4_GROUP_SIZE;
    const uint4* w_row4 = reinterpret_cast<const uint4*>(Wp + static_cast<size_t>(n) * k_words);
    const __half* s_row = scales + static_cast<size_t>(n) * num_groups;
    const __half* z_row = zeros + static_cast<size_t>(n) * num_groups;

    float acc = 0.0f;
    for (int idx = lane; idx < k_vec4; idx += 32) {
        uint4 pack4 = w_row4[idx];
        int k_base = idx * 32;
        int g = k_base / W4_GROUP_SIZE; // same group for all 32 weights!
        float s = __half2float(s_row[g]);
        float z = __half2float(z_row[g]);
        float neg_zs = -z * s;

        uint32_t words[4] = {pack4.x, pack4.y, pack4.z, pack4.w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t packed = words[u];
            float4 raw_x = sx4[idx * 4 + u];
            const __half2* hx = reinterpret_cast<const __half2*>(&raw_x);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 xf = __half22float2(hx[p]);
                float q0 = static_cast<float>((packed >> (8 * p + 0)) & 0xFu);
                float q1 = static_cast<float>((packed >> (8 * p + 4)) & 0xFu);
                acc = fmaf(fmaf(q0, s, neg_zs), xf.x, acc);
                acc = fmaf(fmaf(q1, s, neg_zs), xf.y, acc);
            }
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) y[n] = __float2half(acc);
}

void launch_dequant_gemv_int4(const __half* x, const uint32_t* W_packed,
                              const __half* scales, const __half* zeros,
                              __half* y, int K, int N, int version) {
    if (version == 0) {
        int threads = 256;
        int blocks = (N + threads - 1) / threads;
        w4a16_v0_kernel<<<blocks, threads>>>(x, W_packed, scales, zeros, y, K, N);
    } else if (version == 1) {
        int warps_per_block = 4;
        int threads = warps_per_block * 32;
        int blocks = (N + warps_per_block - 1) / warps_per_block;
        w4a16_v1_warp_kernel<<<blocks, threads>>>(x, W_packed, scales, zeros, y, K, N);
    } else if (version == 2) {
        if ((K % 32 == 0) && (K <= 16384)) {
            int blocks = (N + 3) / 4;
            w4a16_v2_smem_uint4_kernel<<<blocks, 128, K * sizeof(__half)>>>(
                x, W_packed, scales, zeros, y, K, N);
        } else {
            int blocks = (N + 3) / 4;
            w4a16_v1_warp_kernel<<<blocks, 128>>>(x, W_packed, scales, zeros, y, K, N);
        }
    } else {
        fprintf(stderr, "Unknown version %d\n", version);
        std::exit(EXIT_FAILURE);
    }
}
