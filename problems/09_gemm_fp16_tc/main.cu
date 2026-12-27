#include "cuda_utils.cuh"
#include "kernel.cuh"

static void run_cublas_hgemm(cublasHandle_t handle, const __half* dA, const __half* dB,
                             __half* dC, int M, int N, int K) {
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                              N, M, K, &alpha,
                              dB, CUDA_R_16F, N,
                              dA, CUDA_R_16F, K,
                              &beta,
                              dC, CUDA_R_16F, N,
                              CUBLAS_COMPUTE_32F,
                              CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

static bool test_version(int v, const CliOptions& opt, cublasHandle_t handle) {
    printf("\n--- %s (version %d) ---\n", gemm_fp16_version_name(v), v);
    bool all_pass = true;

    if (!opt.bench_only) {
        const int shapes[][3] = {{128, 128, 64}, {160, 144, 80}, {256, 256, 128}, {512, 512, 256}};
        for (const auto& s : shapes) {
            int M = s[0], N = s[1], K = s[2];
            std::vector<float> hAf(M * K), hBf(K * N);
            fill_uniform(hAf, -0.5f, 0.5f, M * 5 + K);
            fill_uniform(hBf, -0.5f, 0.5f, K * 9 + N);
            auto hA = fp32_to_fp16(hAf);
            auto hB = fp32_to_fp16(hBf);

            __half *dA, *dB, *dC, *dRef;
            CUDA_CHECK(cudaMalloc(&dA, static_cast<size_t>(M) * K * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&dB, static_cast<size_t>(K) * N * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&dC, static_cast<size_t>(M) * N * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&dRef, static_cast<size_t>(M) * N * sizeof(__half)));
            CUDA_CHECK(cudaMemcpy(dA, hA.data(), static_cast<size_t>(M) * K * sizeof(__half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dB, hB.data(), static_cast<size_t>(K) * N * sizeof(__half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(dC, 0, static_cast<size_t>(M) * N * sizeof(__half)));

            run_cublas_hgemm(handle, dA, dB, dRef, M, N, K);
            launch_gemm_fp16_tc(dA, dB, dC, M, N, K, v);
            CUDA_CHECK(cudaGetLastError());

            std::vector<__half> hC(M * N), hRef(M * N);
            CUDA_CHECK(cudaMemcpy(hC.data(), dC, static_cast<size_t>(M) * N * sizeof(__half), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hRef.data(), dRef, static_cast<size_t>(M) * N * sizeof(__half), cudaMemcpyDeviceToHost));

            auto hCf = fp16_to_fp32(hC);
            auto hReff = fp16_to_fp32(hRef);
            char name[48];
            snprintf(name, sizeof(name), "%dx%dx%d FP16", M, N, K);
            if (!print_check(name, check_close(hCf.data(), hReff.data(), static_cast<size_t>(M) * N, 2e-2f, 1e-2f))) {
                all_pass = false;
            }
            CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB));
            CUDA_CHECK(cudaFree(dC)); CUDA_CHECK(cudaFree(dRef));
        }
    }

    const int bench_sizes[] = {2048, 4096};
    for (int S : bench_sizes) {
        int M = S, N = S, K = S;
        __half *dA, *dB, *dC;
        CUDA_CHECK(cudaMalloc(&dA, static_cast<size_t>(M) * K * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&dB, static_cast<size_t>(K) * N * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&dC, static_cast<size_t>(M) * N * sizeof(__half)));
        CUDA_CHECK(cudaMemset(dA, 0, static_cast<size_t>(M) * K * sizeof(__half)));
        CUDA_CHECK(cudaMemset(dB, 0, static_cast<size_t>(K) * N * sizeof(__half)));

        double flops = 2.0 * M * N * K;
        auto st_ref = benchmark_kernel([&]() { run_cublas_hgemm(handle, dA, dB, dC, M, N, K); },
                                       opt.warmup, opt.iters, false);
        double ref_tflops = (flops / (st_ref.median_ms * 1e-3)) / 1e12;

        auto st = benchmark_kernel([&]() { launch_gemm_fp16_tc(dA, dB, dC, M, N, K, v); },
                                   opt.warmup, opt.iters, false);
        char label[48];
        snprintf(label, sizeof(label), "HGEMM %dx%dx%d", M, N, K);
        print_compute_report(label, st, flops, ref_tflops);

        CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dC));
    }
    return all_pass;
}

int main(int argc, char** argv) {
    CliOptions opt = parse_cli(argc, argv);
    printf("=== 09 FP16 Tensor Core GEMM ===\n");
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    bool ok = true;
    if (opt.all_versions) {
        for (int v = 0; v < gemm_fp16_num_versions(); ++v) {
            if (!test_version(v, opt, handle)) ok = false;
        }
    } else {
        ok = test_version(opt.version, opt, handle);
    }
    CUBLAS_CHECK(cublasDestroy(handle));
    return ok ? 0 : 1;
}
