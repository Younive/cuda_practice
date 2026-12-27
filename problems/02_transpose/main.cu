#include "cuda_utils.cuh"
#include "kernel.cuh"

static void cpu_transpose(const float* A, float* B, int M, int N) {
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j)
            B[static_cast<size_t>(j) * M + i] = A[static_cast<size_t>(i) * N + j];
}

static bool test_version(int v, const CliOptions& opt) {
    printf("\n--- %s (version %d) ---\n", transpose_version_name(v), v);
    bool all_pass = true;

    if (!opt.bench_only) {
        const int shapes[][2] = {{32, 32}, {33, 65}, {127, 259}, {1025, 511}};
        for (const auto& s : shapes) {
            int M = s[0], N = s[1];
            size_t elems = static_cast<size_t>(M) * N;
            std::vector<float> hA(elems), hB(elems, 0.0f), hRef(elems);
            fill_uniform(hA, -10.0f, 10.0f, M * 31 + N);
            cpu_transpose(hA.data(), hRef.data(), M, N);

            float *dA, *dB;
            CUDA_CHECK(cudaMalloc(&dA, elems * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&dB, elems * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(dA, hA.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(dB, 0, elems * sizeof(float)));

            launch_transpose(dA, dB, M, N, v);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(hB.data(), dB, elems * sizeof(float), cudaMemcpyDeviceToHost));

            char name[48];
            snprintf(name, sizeof(name), "%dx%d", M, N);
            if (!print_check(name, check_close(hB.data(), hRef.data(), elems, 0.0f, 0.0f))) {
                all_pass = false;
            }
            CUDA_CHECK(cudaFree(dA));
            CUDA_CHECK(cudaFree(dB));
        }
    }

    const int M = 4096, N = 4096;
    size_t elems = static_cast<size_t>(M) * N;
    float *dA, *dB;
    CUDA_CHECK(cudaMalloc(&dA, elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, elems * sizeof(float)));
    CUDA_CHECK(cudaMemset(dA, 1, elems * sizeof(float)));

    auto st = benchmark_kernel([&]() { launch_transpose(dA, dB, M, N, v); },
                               opt.warmup, opt.iters, true);
    print_bw_report("4096x4096 FP32 (128 MiB)", st, 2.0 * static_cast<double>(elems) * sizeof(float));

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    return all_pass;
}

int main(int argc, char** argv) {
    CliOptions opt = parse_cli(argc, argv);
    printf("=== 02 Matrix Transpose ===\n");
    bool ok = true;
    if (opt.all_versions) {
        for (int v = 0; v < transpose_num_versions(); ++v) {
            if (!test_version(v, opt)) ok = false;
        }
    } else {
        ok = test_version(opt.version, opt);
    }
    return ok ? 0 : 1;
}
