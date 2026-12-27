#include "cuda_utils.cuh"
#include "kernel.cuh"

static void run_cublas_sgemm(cublasHandle_t handle, const float* dA, const float* dB,
                             float* dC, int M, int N, int K) {
    float alpha = 1.0f, beta = 0.0f;
    // Row-major C(M,N) = A(M,K) * B(K,N)  <=>  Col-major C^T(N,M) = B^T(N,K) * A^T(K,M)
    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                             N, M, K, &alpha, dB, N, dA, K, &beta, dC, N));
}

static bool test_version(int v, const CliOptions& opt, cublasHandle_t handle) {
    printf("\n--- %s (version %d) ---\n", gemm_fp32_version_name(v), v);
    bool all_pass = true;

    if (!opt.bench_only) {
        const int shapes[][3] = {{64, 64, 64}, {129, 131, 67}, {513, 257, 129}, {512, 512, 512}};
        for (const auto& s : shapes) {
            int M = s[0], N = s[1], K = s[2];
            std::vector<float> hA(M * K), hB(K * N), hC(M * N, 0.0f), hRef(M * N);
            fill_uniform(hA, -1.0f, 1.0f, M * 3 + K);
            fill_uniform(hB, -1.0f, 1.0f, K * 7 + N);

            float *dA, *dB, *dC, *dRef;
            CUDA_CHECK(cudaMalloc(&dA, static_cast<size_t>(M) * K * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&dB, static_cast<size_t>(K) * N * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&dC, static_cast<size_t>(M) * N * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&dRef, static_cast<size_t>(M) * N * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(dA, hA.data(), static_cast<size_t>(M) * K * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dB, hB.data(), static_cast<size_t>(K) * N * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(dC, 0, static_cast<size_t>(M) * N * sizeof(float)));

            run_cublas_sgemm(handle, dA, dB, dRef, M, N, K);
            launch_gemm_fp32(dA, dB, dC, M, N, K, v);
            CUDA_CHECK(cudaGetLastError());

            CUDA_CHECK(cudaMemcpy(hC.data(), dC, static_cast<size_t>(M) * N * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hRef.data(), dRef, static_cast<size_t>(M) * N * sizeof(float), cudaMemcpyDeviceToHost));

            char name[48];
            snprintf(name, sizeof(name), "%dx%dx%d", M, N, K);
            if (!print_check(name, check_close(hC.data(), hRef.data(), static_cast<size_t>(M) * N, 1e-2f, 1e-3f))) {
                all_pass = false;
            }
            CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB));
            CUDA_CHECK(cudaFree(dC)); CUDA_CHECK(cudaFree(dRef));
        }
    }

    const int bench_sizes[] = {2048};
    for (int S : bench_sizes) {
        int M = S, N = S, K = S;
        float *dA, *dB, *dC;
        CUDA_CHECK(cudaMalloc(&dA, static_cast<size_t>(M) * K * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dB, static_cast<size_t>(K) * N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dC, static_cast<size_t>(M) * N * sizeof(float)));
        CUDA_CHECK(cudaMemset(dA, 0, static_cast<size_t>(M) * K * sizeof(float)));
        CUDA_CHECK(cudaMemset(dB, 0, static_cast<size_t>(K) * N * sizeof(float)));

        double flops = 2.0 * M * N * K;
        auto st_ref = benchmark_kernel([&]() { run_cublas_sgemm(handle, dA, dB, dC, M, N, K); },
                                       opt.warmup, opt.iters, false);
        double ref_tflops = (flops / (st_ref.median_ms * 1e-3)) / 1e12;

        auto st = benchmark_kernel([&]() { launch_gemm_fp32(dA, dB, dC, M, N, K, v); },
                                   opt.warmup, opt.iters, false);
        char label[48];
        snprintf(label, sizeof(label), "SGEMM %dx%dx%d", M, N, K);
        print_compute_report(label, st, flops, ref_tflops);

        CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dC));
    }
    return all_pass;
}

int main(int argc, char** argv) {
    CliOptions opt = parse_cli(argc, argv);
    printf("=== 08 FP32 SGEMM Mastery ===\n");
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    bool ok = true;
    if (opt.all_versions) {
        for (int v = 0; v < gemm_fp32_num_versions(); ++v) {
            if (!test_version(v, opt, handle)) ok = false;
        }
    } else {
        ok = test_version(opt.version, opt, handle);
    }
    CUBLAS_CHECK(cublasDestroy(handle));
    return ok ? 0 : 1;
}
