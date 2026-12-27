#include "kernel.cuh"
#include "cuda_utils.cuh"

int fused_act_num_versions() { return 3; }

const char* fused_act_version_name(int version) {
    switch (version) {
        case 0: return "v0_unfused_scalar";
        case 1: return "v1_fused_scalar";
        case 2: return "v2_fused_float4";
        default: return "unknown";
    }
}

__device__ __forceinline__ float silu_fn(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float gelu_tanh_fn(float z) {
    constexpr float kAlpha = 0.7978845608028654f;
    float inner = kAlpha * (z + 0.044715f * z * z * z);
    return 0.5f * z * (1.0f + tanhf(inner));
}

// --- SwiGLU kernels ---
__global__ void silu_only_kernel(const float* __restrict__ gate, float* __restrict__ tmp, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) tmp[i] = silu_fn(gate[i]);
}

__global__ void mul_only_kernel(const float* __restrict__ tmp, const float* __restrict__ up,
                                float* __restrict__ out, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = tmp[i] * up[i];
}

__global__ void swiglu_v1_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                 float* __restrict__ out, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        out[i] = silu_fn(gate[i]) * up[i];
    }
}

__global__ void swiglu_v2_float4_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                        float* __restrict__ out, size_t n) {
    size_t n4 = n / 4;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    const float4* g4 = reinterpret_cast<const float4*>(gate);
    const float4* u4 = reinterpret_cast<const float4*>(up);
    float4* o4 = reinterpret_cast<float4*>(out);

    for (size_t i = idx; i < n4; i += stride) {
        float4 g = g4[i];
        float4 u = u4[i];
        float4 o;
        o.x = silu_fn(g.x) * u.x;
        o.y = silu_fn(g.y) * u.y;
        o.z = silu_fn(g.z) * u.z;
        o.w = silu_fn(g.w) * u.w;
        o4[i] = o;
    }
    size_t tail = n4 * 4;
    if (idx < n - tail) {
        size_t t = tail + idx;
        out[t] = silu_fn(gate[t]) * up[t];
    }
}

// --- Bias + GELU kernels ---
__global__ void bias_gelu_scalar_kernel(const float* __restrict__ x, const float* __restrict__ bias,
                                        float* __restrict__ out, int R, int D) {
    size_t total = static_cast<size_t>(R) * D;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < total; i += stride) {
        int c = static_cast<int>(i % D);
        out[i] = gelu_tanh_fn(x[i] + bias[c]);
    }
}

__global__ void bias_gelu_float4_kernel(const float* __restrict__ x, const float* __restrict__ bias,
                                        float* __restrict__ out, int R, int D) {
    int d4 = D / 4;
    size_t total4 = static_cast<size_t>(R) * d4;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    const float4* x4 = reinterpret_cast<const float4*>(x);
    const float4* b4 = reinterpret_cast<const float4*>(bias);
    float4* o4 = reinterpret_cast<float4*>(out);

    for (size_t i = idx; i < total4; i += stride) {
        float4 xv = x4[i];
        float4 bv = b4[i % d4];
        float4 ov;
        ov.x = gelu_tanh_fn(xv.x + bv.x);
        ov.y = gelu_tanh_fn(xv.y + bv.y);
        ov.z = gelu_tanh_fn(xv.z + bv.z);
        ov.w = gelu_tanh_fn(xv.w + bv.w);
        o4[i] = ov;
    }
}

void launch_swiglu(const float* gate, const float* up, float* out, float* tmp, size_t n, int version) {
    const int threads = 256;
    if (version == 0) {
        int blocks = static_cast<int>((n + threads - 1) / threads);
        silu_only_kernel<<<blocks, threads>>>(gate, tmp, n);
        mul_only_kernel<<<blocks, threads>>>(tmp, up, out, n);
    } else if (version == 1) {
        int blocks = std::min(static_cast<int>((n + threads - 1) / threads), 20 * 16);
        if (blocks < 1) blocks = 1;
        swiglu_v1_kernel<<<blocks, threads>>>(gate, up, out, n);
    } else if (version == 2) {
        size_t n4 = (n + 3) / 4;
        int blocks = std::min(static_cast<int>((n4 + threads - 1) / threads), 20 * 16);
        if (blocks < 1) blocks = 1;
        swiglu_v2_float4_kernel<<<blocks, threads>>>(gate, up, out, n);
    } else {
        fprintf(stderr, "Unknown version %d\n", version);
        std::exit(EXIT_FAILURE);
    }
}

void launch_bias_gelu(const float* x, const float* bias, float* out, int R, int D, int version) {
    const int threads = 256;
    size_t total = static_cast<size_t>(R) * D;
    if (version == 2 && (D % 4 == 0)) {
        size_t total4 = total / 4;
        int blocks = std::min(static_cast<int>((total4 + threads - 1) / threads), 20 * 16);
        if (blocks < 1) blocks = 1;
        bias_gelu_float4_kernel<<<blocks, threads>>>(x, bias, out, R, D);
    } else {
        int blocks = std::min(static_cast<int>((total + threads - 1) / threads), 20 * 16);
        if (blocks < 1) blocks = 1;
        bias_gelu_scalar_kernel<<<blocks, threads>>>(x, bias, out, R, D);
    }
}
