#include "cuda_utils.cuh"
#include "kernel.cuh"

static void cpu_dequant_gemv(const std::vector<__half>& x,
                             const std::vector<uint32_t>& Wp,
                             const std::vector<__half>& scales,
                             const std::vector<__half>& zeros,
                             std::vector<float>& y_ref, int K, int N) {
    int num_groups = K / W4_GROUP_SIZE;
    int k_words = K / 8;
    for (int n = 0; n < N; ++n) {
        double acc = 0.0;
        for (int w = 0; w < k_words; ++w) {
            uint32_t packed = Wp[static_cast<size_t>(n) * k_words + w];
            int k_base = w * 8;
            int g = k_base / W4_GROUP_SIZE;
            double s = __half2float(scales[static_cast<size_t>(n) * num_groups + g]);
            double z = __half2float(zeros[static_cast<size_t>(n) * num_groups + g]);
            for (int j = 0; j < 8; ++j) {
                uint32_t q = (packed >> (4 * j)) & 0xFu;
                double w_val = (static_cast<double>(q) - z) * s;
                acc += w_val * __half2float(x[k_base + j]);
            }
        }
        y_ref[n] = __half2float(__float2half(static_cast<float>(acc)));
    }
}

static bool test_version(int v, const CliOptions& opt, cublasHandle_t handle) {
    printf("\n--- %s (version %d) ---\n", dequant_gemv_version_name(v), v);
    bool all_pass = true;

    if (!opt.bench_only) {
        const int shapes[][2] = {{128, 64}, {512, 257}, {4096, 1024}};
        for (const auto& cfg : shapes) {
            int K = cfg[0], N = cfg[1];
            int num_groups = K / W4_GROUP_SIZE;
            int k_words = K / 8;

            std::vector<float> hxf(K), hsf(static_cast<size_t>(N) * num_groups),
                hzf(static_cast<size_t>(N) * num_groups), hy_ref(N);
            fill_uniform(hxf, -0.5f, 0.5f, K + N);
            fill_uniform(hsf, 0.01f, 0.05f, K * 3 + N);
            fill_uniform(hzf, 6.0f, 9.0f, K * 5 + N);
            auto hx = fp32_to_fp16(hxf);
            auto hs = fp32_to_fp16(hsf);
            auto hz = fp32_to_fp16(hzf);

            std::vector<uint32_t> hWp(static_cast<size_t>(N) * k_words);
            std::mt19937 rng(K * 11 + N);
            for (uint32_t& w : hWp) w = rng();

            cpu_dequant_gemv(hx, hWp, hs, hz, hy_ref, K, N);

            __half *dx, *ds, *dz, *dy;
            uint32_t* dWp;
            CUDA_CHECK(cudaMalloc(&dx, K * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&dWp, hWp.size() * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&ds, hs.size() * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&dz, hz.size() * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&dy, N * sizeof(__half)));
            CUDA_CHECK(cudaMemcpy(dx, hx.data(), K * sizeof(__half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dWp, hWp.data(), hWp.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(ds, hs.data(), hs.size() * sizeof(__half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dz, hz.data(), hz.size() * sizeof(__half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(dy, 0, N * sizeof(__half)));

            launch_dequant_gemv_int4(dx, dWp, ds, dz, dy, K, N, v);
            CUDA_CHECK(cudaGetLastError());

            std::vector<__half> hy(N);
            CUDA_CHECK(cudaMemcpy(hy.data(), dy, N * sizeof(__half), cudaMemcpyDeviceToHost));
            auto hyf = fp16_to_fp32(hy);

            char name[48];
            snprintf(name, sizeof(name), "K=%d N=%d W4A16", K, N);
            if (!print_check(name, check_close(hyf.data(), hy_ref.data(), N, 2e-2f, 1e-2f))) {
                all_pass = false;
            }
            CUDA_CHECK(cudaFree(dx)); CUDA_CHECK(cudaFree(dWp));
            CUDA_CHECK(cudaFree(ds)); CUDA_CHECK(cudaFree(dz)); CUDA_CHECK(cudaFree(dy));
        }
    }

    // Benchmark: LLaMA-7B FFN projection (K=4096, N=11008) vs FP16 cuBLAS GEMV!
    int K = 4096, N = 11008;
    int num_groups = K / W4_GROUP_SIZE;
    int k_words = K / 8;
    size_t w4_bytes = static_cast<size_t>(N) * k_words * sizeof(uint32_t)
                    + 2ULL * N * num_groups * sizeof(__half)
                    + (K + N) * sizeof(__half);

    __half *dx, *ds, *dz, *dy, *dW_fp16;
    uint32_t* dWp;
    CUDA_CHECK(cudaMalloc(&dx, K * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dWp, static_cast<size_t>(N) * k_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&ds, static_cast<size_t>(N) * num_groups * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dz, static_cast<size_t>(N) * num_groups * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dy, N * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dW_fp16, static_cast<size_t>(N) * K * sizeof(__half)));
    CUDA_CHECK(cudaMemset(dx, 0, K * sizeof(__half)));
    CUDA_CHECK(cudaMemset(dWp, 0, static_cast<size_t>(N) * k_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(ds, 0, static_cast<size_t>(N) * num_groups * sizeof(__half)));
    CUDA_CHECK(cudaMemset(dz, 0, static_cast<size_t>(N) * num_groups * sizeof(__half)));
    CUDA_CHECK(cudaMemset(dW_fp16, 0, static_cast<size_t>(N) * K * sizeof(__half)));

    float alpha = 1.0f, beta = 0.0f;
    auto st_fp16 = benchmark_kernel(
        [&]() {
            // y[1, N] = x[1, K] @ W_fp16[N, K]^T  <=>  col-major W_fp16(K, N)^T * x(K, 1)
            CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                      N, 1, K, &alpha,
                                      dW_fp16, CUDA_R_16F, K,
                                      dx, CUDA_R_16F, K,
                                      &beta,
                                      dy, CUDA_R_16F, N,
                                      CUBLAS_COMPUTE_32F,
                                      CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        },
        opt.warmup, opt.iters, true);

    auto st_w4 = benchmark_kernel(
        [&]() { launch_dequant_gemv_int4(dx, dWp, ds, dz, dy, K, N, v); },
        opt.warmup, opt.iters, true);

    print_bw_report("W4A16 4096x11008 (24 MiB)", st_w4, static_cast<double>(w4_bytes));
    printf("  [VS FP16] cuBLAS FP16 GEMV=%.3f ms | W4A16 speedup=%.2fx\n",
           st_fp16.median_ms, st_fp16.median_ms / st_w4.median_ms);

    CUDA_CHECK(cudaFree(dx)); CUDA_CHECK(cudaFree(dWp));
    CUDA_CHECK(cudaFree(ds)); CUDA_CHECK(cudaFree(dz));
    CUDA_CHECK(cudaFree(dy)); CUDA_CHECK(cudaFree(dW_fp16));
    return all_pass;
}

int main(int argc, char** argv) {
    CliOptions opt = parse_cli(argc, argv);
    printf("=== 14 W4A16 Quantized INT4 GEMV ===\n");
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    bool ok = true;
    if (opt.all_versions) {
        for (int v = 0; v < dequant_gemv_num_versions(); ++v) {
            if (!test_version(v, opt, handle)) ok = false;
        }
    } else {
        ok = test_version(opt.version, opt, handle);
    }
    CUBLAS_CHECK(cublasDestroy(handle));
    return ok ? 0 : 1;
}
