#include "cuda_utils.cuh"
#include "kernel.cuh"

static void cpu_vec_add(const float* A, const float* B, float* C, size_t n) {
    for (size_t i = 0; i < n; ++i) C[i] = A[i] + B[i];
}

static bool test_version(int v, const CliOptions& opt) {
    printf("\n--- %s (version %d) ---\n", vec_add_version_name(v), v);
    bool all_pass = true;

    if (!opt.bench_only) {
        const size_t shapes[] = {1, 3, 4, 7, 1023, 1000003};
        for (size_t n : shapes) {
            std::vector<float> hA(n), hB(n), hC(n, 0.0f), hRef(n);
            fill_uniform(hA, -5.0f, 5.0f, 100 + static_cast<uint32_t>(n));
            fill_uniform(hB, -5.0f, 5.0f, 200 + static_cast<uint32_t>(n));
            cpu_vec_add(hA.data(), hB.data(), hRef.data(), n);

            float *dA, *dB, *dC;
            CUDA_CHECK(cudaMalloc(&dA, n * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&dB, n * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&dC, n * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(dA, hA.data(), n * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dB, hB.data(), n * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(dC, 0, n * sizeof(float)));

            launch_vec_add(dA, dB, dC, n, v);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(hC.data(), dC, n * sizeof(float), cudaMemcpyDeviceToHost));

            char name[48];
            snprintf(name, sizeof(name), "N=%zu", n);
            if (!print_check(name, check_close(hC.data(), hRef.data(), n, 1e-5f, 1e-5f))) {
                all_pass = false;
            }
            CUDA_CHECK(cudaFree(dA));
            CUDA_CHECK(cudaFree(dB));
            CUDA_CHECK(cudaFree(dC));
        }
    }

    // Benchmark: 16M floats -> 64 MiB * 3 = 192 MiB traffic
    const size_t N = 16ULL * 1024 * 1024;
    float *dA, *dB, *dC;
    CUDA_CHECK(cudaMalloc(&dA, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC, N * sizeof(float)));
    CUDA_CHECK(cudaMemset(dA, 1, N * sizeof(float)));
    CUDA_CHECK(cudaMemset(dB, 2, N * sizeof(float)));

    auto st = benchmark_kernel([&]() { launch_vec_add(dA, dB, dC, N, v); },
                               opt.warmup, opt.iters, true);
    print_bw_report("N=16M FP32 (192 MiB)", st, 3.0 * static_cast<double>(N) * sizeof(float));

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
    return all_pass;
}

int main(int argc, char** argv) {
    CliOptions opt = parse_cli(argc, argv);
    printf("=== 01 Elementwise Vector Add ===\n");
    bool ok = true;
    if (opt.all_versions) {
        for (int v = 0; v < vec_add_num_versions(); ++v) {
            if (!test_version(v, opt)) ok = false;
        }
    } else {
        ok = test_version(opt.version, opt);
    }
    return ok ? 0 : 1;
}
