#include "cuda_utils.cuh"

__global__ void copy_float4_kernel(const float4* __restrict__ src,
                                   float4* __restrict__ dst,
                                   size_t n4) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n4; i += stride) {
        dst[i] = src[i];
    }
}

static void benchmark_d2d_bandwidth() {
    const size_t bytes = 128ULL * 1024 * 1024; // 128 MiB >> 2 MiB L2
    void* d_src = nullptr;
    void* d_dst = nullptr;
    CUDA_CHECK(cudaMalloc(&d_src, bytes));
    CUDA_CHECK(cudaMalloc(&d_dst, bytes));
    CUDA_CHECK(cudaMemset(d_src, 1, bytes));

    auto st_memcpy = benchmark_kernel(
        [&]() { CUDA_CHECK(cudaMemcpyAsync(d_dst, d_src, bytes, cudaMemcpyDeviceToDevice)); },
        5, 25, true);
    print_bw_report("cudaMemcpyAsync D2D", st_memcpy, 2.0 * static_cast<double>(bytes));

    const size_t n4 = bytes / sizeof(float4);
    auto st_kern = benchmark_kernel(
        [&]() {
            copy_float4_kernel<<<320, 256>>>(static_cast<const float4*>(d_src),
                                             static_cast<float4*>(d_dst), n4);
        },
        5, 25, true);
    print_bw_report("SM float4 copy (128 MiB)", st_kern, 2.0 * static_cast<double>(bytes));

    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaFree(d_dst));
}

static void benchmark_cublas(int M, int N, int K) {
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));

    // FP32 SGEMM
    {
        float *dA, *dB, *dC;
        CUDA_CHECK(cudaMalloc(&dA, static_cast<size_t>(M) * K * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dB, static_cast<size_t>(K) * N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dC, static_cast<size_t>(M) * N * sizeof(float)));
        CUDA_CHECK(cudaMemset(dA, 0, static_cast<size_t>(M) * K * sizeof(float)));
        CUDA_CHECK(cudaMemset(dB, 0, static_cast<size_t>(K) * N * sizeof(float)));
        float alpha = 1.0f, beta = 0.0f;

        auto st = benchmark_kernel(
            [&]() {
                CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                         N, M, K, &alpha, dB, N, dA, K, &beta, dC, N));
            },
            5, 20, false);
        char label[64];
        snprintf(label, sizeof(label), "cuBLAS FP32 (%dx%dx%d)", M, N, K);
        print_compute_report(label, st, 2.0 * M * N * K);

        CUDA_CHECK(cudaFree(dA));
        CUDA_CHECK(cudaFree(dB));
        CUDA_CHECK(cudaFree(dC));
    }

    // FP16 Tensor Core GEMM (FP32 accum)
    {
        __half *dA, *dB, *dC;
        CUDA_CHECK(cudaMalloc(&dA, static_cast<size_t>(M) * K * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&dB, static_cast<size_t>(K) * N * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&dC, static_cast<size_t>(M) * N * sizeof(__half)));
        CUDA_CHECK(cudaMemset(dA, 0, static_cast<size_t>(M) * K * sizeof(__half)));
        CUDA_CHECK(cudaMemset(dB, 0, static_cast<size_t>(K) * N * sizeof(__half)));
        float alpha = 1.0f, beta = 0.0f;

        auto st = benchmark_kernel(
            [&]() {
                CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                          N, M, K, &alpha,
                                          dB, CUDA_R_16F, N,
                                          dA, CUDA_R_16F, K,
                                          &beta,
                                          dC, CUDA_R_16F, N,
                                          CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            },
            5, 20, false);
        char label[64];
        snprintf(label, sizeof(label), "cuBLAS FP16-TC (%dx%dx%d)", M, N, K);
        print_compute_report(label, st, 2.0 * M * N * K);

        CUDA_CHECK(cudaFree(dA));
        CUDA_CHECK(cudaFree(dB));
        CUDA_CHECK(cudaFree(dC));
    }

    CUBLAS_CHECK(cublasDestroy(handle));
}

int main() {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    cudaDeviceProp p{};
    CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
    int drv = 0, rt = 0;
    CUDA_CHECK(cudaDriverGetVersion(&drv));
    CUDA_CHECK(cudaRuntimeGetVersion(&rt));

    double bw_gbs = 2.0 * p.memoryClockRate * (p.memoryBusWidth / 8.0) / 1.0e6;
    printf("=== CUDA Device Probe ===\n");
    printf("Device 0: %s (sm_%d%d)\n", p.name, p.major, p.minor);
    printf("Driver/Runtime: %d.%d / %d.%d\n", drv / 1000, (drv % 1000) / 10, rt / 1000, (rt % 1000) / 10);
    printf("SMs: %d | Max Threads/SM: %d (%d warps) | Max Blocks/SM: %d\n",
           p.multiProcessorCount, p.maxThreadsPerMultiProcessor,
           p.maxThreadsPerMultiProcessor / p.warpSize, p.maxBlocksPerMultiProcessor);
    printf("VRAM: %.1f MiB | Bus: %d-bit @ %d MHz | Theoretical BW: %.2f GB/s\n",
           p.totalGlobalMem / (1024.0 * 1024.0), p.memoryBusWidth, p.memoryClockRate / 1000, bw_gbs);
    printf("L2 Cache: %d KiB | SMEM/SM: %zu KiB | SMEM/Block: %zu KiB (opt-in %zu KiB)\n",
           p.l2CacheSize / 1024, p.sharedMemPerMultiprocessor / 1024,
           p.sharedMemPerBlock / 1024, p.sharedMemPerBlockOptin / 1024);
    printf("Regs/SM: %d | Regs/Block: %d\n\n", p.regsPerMultiprocessor, p.regsPerBlock);

    printf("=== Empirical Roofline Baselines ===\n");
    benchmark_d2d_bandwidth();
    benchmark_cublas(2048, 2048, 2048);
    benchmark_cublas(4096, 4096, 4096);
    return 0;
}
