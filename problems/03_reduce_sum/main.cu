#include "cuda_utils.cuh"
#include "kernel.cuh"

static float cpu_reduce_sum(const float* x, size_t n) {
    double acc = 0.0;
    for (size_t i = 0; i < n; ++i) acc += static_cast<double>(x[i]);
    return static_cast<float>(acc);
}

static bool test_version(int v, const CliOptions& opt) {
    printf("\n--- %s (version %d) ---\n", reduce_sum_version_name(v), v);
    bool all_pass = true;

    if (!opt.bench_only) {
        const size_t shapes[] = {1, 7, 31, 32, 33, 255, 256, 100003};
        for (size_t n : shapes) {
            std::vector<float> hx(n);
            fill_uniform(hx, -1.0f, 1.0f, 300 + static_cast<uint32_t>(n));
            float ref = cpu_reduce_sum(hx.data(), n);

            float *dx, *dout;
            CUDA_CHECK(cudaMalloc(&dx, n * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&dout, sizeof(float)));
            CUDA_CHECK(cudaMemcpy(dx, hx.data(), n * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(dout, 0, sizeof(float)));

            launch_reduce_sum(dx, dout, n, v);
            CUDA_CHECK(cudaGetLastError());
            float got = 0.0f;
            CUDA_CHECK(cudaMemcpy(&got, dout, sizeof(float), cudaMemcpyDeviceToHost));

            char name[48];
            snprintf(name, sizeof(name), "N=%zu", n);
            if (!print_check(name, check_close(&got, &ref, 1, 1e-2f, 1e-3f))) {
                all_pass = false;
            }
            CUDA_CHECK(cudaFree(dx));
            CUDA_CHECK(cudaFree(dout));
        }
    }

    const size_t N = 32ULL * 1024 * 1024; // 128 MiB
    float *dx, *dout;
    CUDA_CHECK(cudaMalloc(&dx, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dout, sizeof(float)));
    CUDA_CHECK(cudaMemset(dx, 0, N * sizeof(float)));

    auto st = benchmark_kernel([&]() { launch_reduce_sum(dx, dout, N, v); },
                               opt.warmup, opt.iters, true);
    print_bw_report("N=32M FP32 (128 MiB)", st, static_cast<double>(N) * sizeof(float));

    CUDA_CHECK(cudaFree(dx));
    CUDA_CHECK(cudaFree(dout));
    return all_pass;
}

int main(int argc, char** argv) {
    CliOptions opt = parse_cli(argc, argv);
    printf("=== 03 Parallel Sum Reduction ===\n");
    bool ok = true;
    if (opt.all_versions) {
        for (int v = 0; v < reduce_sum_num_versions(); ++v) {
            if (!test_version(v, opt)) ok = false;
        }
    } else {
        ok = test_version(opt.version, opt);
    }
    return ok ? 0 : 1;
}
