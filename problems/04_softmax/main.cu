#include "cuda_utils.cuh"
#include "kernel.cuh"

static void cpu_softmax(const float* x, float* y, int R, int C) {
    for (int r = 0; r < R; ++r) {
        const float* xr = x + static_cast<size_t>(r) * C;
        float* yr = y + static_cast<size_t>(r) * C;
        float m = xr[0];
        for (int c = 1; c < C; ++c) m = std::max(m, xr[c]);
        double sum = 0.0;
        for (int c = 0; c < C; ++c) sum += std::exp(static_cast<double>(xr[c] - m));
        for (int c = 0; c < C; ++c) yr[c] = static_cast<float>(std::exp(static_cast<double>(xr[c] - m)) / sum);
    }
}

static bool test_version(int v, const CliOptions& opt) {
    printf("\n--- %s (version %d) ---\n", softmax_version_name(v), v);
    bool all_pass = true;

    if (!opt.bench_only) {
        const int shapes[][2] = {{16, 1}, {16, 7}, {32, 33}, {64, 513}, {128, 1024}, {16, 8192}};
        for (const auto& s : shapes) {
            int R = s[0], C = s[1];
            size_t elems = static_cast<size_t>(R) * C;
            std::vector<float> hx(elems), hy(elems, 0.0f), href(elems);
            fill_uniform(hx, -10.0f, 10.0f, R * 17 + C);
            cpu_softmax(hx.data(), href.data(), R, C);

            float *dx, *dy;
            CUDA_CHECK(cudaMalloc(&dx, elems * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&dy, elems * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(dx, hx.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(dy, 0, elems * sizeof(float)));

            launch_softmax(dx, dy, R, C, v);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(hy.data(), dy, elems * sizeof(float), cudaMemcpyDeviceToHost));

            char name[48];
            snprintf(name, sizeof(name), "%dx%d", R, C);
            if (!print_check(name, check_close(hy.data(), href.data(), elems, 1e-5f, 1e-4f))) {
                all_pass = false;
            }
            CUDA_CHECK(cudaFree(dx));
            CUDA_CHECK(cudaFree(dy));
        }
    }

    // Benchmark 1: Attention regime (4096 x 1024)
    {
        int R = 4096, C = 1024;
        size_t elems = static_cast<size_t>(R) * C;
        float *dx, *dy;
        CUDA_CHECK(cudaMalloc(&dx, elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dy, elems * sizeof(float)));
        CUDA_CHECK(cudaMemset(dx, 0, elems * sizeof(float)));
        auto st = benchmark_kernel([&]() { launch_softmax(dx, dy, R, C, v); },
                                   opt.warmup, opt.iters, true);
        print_bw_report("Attn 4096x1024 (32 MiB)", st, 2.0 * elems * sizeof(float));
        CUDA_CHECK(cudaFree(dx));
        CUDA_CHECK(cudaFree(dy));
    }

    // Benchmark 2: Vocab regime (512 x 32000)
    {
        int R = 512, C = 32000;
        size_t elems = static_cast<size_t>(R) * C;
        float *dx, *dy;
        CUDA_CHECK(cudaMalloc(&dx, elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dy, elems * sizeof(float)));
        CUDA_CHECK(cudaMemset(dx, 0, elems * sizeof(float)));
        auto st = benchmark_kernel([&]() { launch_softmax(dx, dy, R, C, v); },
                                   opt.warmup, opt.iters, true);
        print_bw_report("Vocab 512x32000 (125 MiB)", st, 2.0 * elems * sizeof(float));
        CUDA_CHECK(cudaFree(dx));
        CUDA_CHECK(cudaFree(dy));
    }
    return all_pass;
}

int main(int argc, char** argv) {
    CliOptions opt = parse_cli(argc, argv);
    printf("=== 04 Row-Wise Softmax ===\n");
    bool ok = true;
    if (opt.all_versions) {
        for (int v = 0; v < softmax_num_versions(); ++v) {
            if (!test_version(v, opt)) ok = false;
        }
    } else {
        ok = test_version(opt.version, opt);
    }
    return ok ? 0 : 1;
}
