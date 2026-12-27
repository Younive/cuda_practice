#include "cuda_utils.cuh"
#include "kernel.cuh"

static void cpu_rmsnorm(const std::vector<__half>& x, const std::vector<__half>& w,
                        std::vector<float>& y_ref, int R, int D, float eps) {
    for (int r = 0; r < R; ++r) {
        double sq = 0.0;
        for (int d = 0; d < D; ++d) {
            double v = __half2float(x[static_cast<size_t>(r) * D + d]);
            sq += v * v;
        }
        double inv_rms = 1.0 / std::sqrt(sq / D + eps);
        for (int d = 0; d < D; ++d) {
            double v = __half2float(x[static_cast<size_t>(r) * D + d]);
            double wd = __half2float(w[d]);
            y_ref[static_cast<size_t>(r) * D + d] =
                __half2float(__float2half(static_cast<float>(v * inv_rms * wd)));
        }
    }
}

static bool test_version(int v, const CliOptions& opt) {
    printf("\n--- %s (version %d) ---\n", rmsnorm_version_name(v), v);
    bool all_pass = true;
    const float eps = 1e-6f;

    if (!opt.bench_only) {
        const int shapes[][2] = {{16, 8}, {32, 33}, {64, 768}, {128, 2048}, {64, 4096}};
        for (const auto& s : shapes) {
            int R = s[0], D = s[1];
            size_t elems = static_cast<size_t>(R) * D;
            std::vector<float> hxf(elems), hwf(D), href(elems);
            fill_normal(hxf, 0.0f, 1.5f, R * 19 + D);
            fill_uniform(hwf, 0.5f, 1.5f, D + 7);
            auto hx = fp32_to_fp16(hxf);
            auto hw = fp32_to_fp16(hwf);
            cpu_rmsnorm(hx, hw, href, R, D, eps);

            __half *dx, *dw, *dy;
            CUDA_CHECK(cudaMalloc(&dx, elems * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&dw, D * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&dy, elems * sizeof(__half)));
            CUDA_CHECK(cudaMemcpy(dx, hx.data(), elems * sizeof(__half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dw, hw.data(), D * sizeof(__half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(dy, 0, elems * sizeof(__half)));

            launch_rmsnorm(dx, dw, dy, R, D, eps, v);
            CUDA_CHECK(cudaGetLastError());

            std::vector<__half> hy(elems);
            CUDA_CHECK(cudaMemcpy(hy.data(), dy, elems * sizeof(__half), cudaMemcpyDeviceToHost));
            auto hyf = fp16_to_fp32(hy);

            char name[48];
            snprintf(name, sizeof(name), "%dx%d FP16", R, D);
            if (!print_check(name, check_close(hyf.data(), href.data(), elems, 2e-3f, 2e-3f))) {
                all_pass = false;
            }
            CUDA_CHECK(cudaFree(dx));
            CUDA_CHECK(cudaFree(dw));
            CUDA_CHECK(cudaFree(dy));
        }
    }

    int R = 8192, D = 4096;
    size_t elems = static_cast<size_t>(R) * D;
    __half *dx, *dw, *dy;
    CUDA_CHECK(cudaMalloc(&dx, elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dw, D * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dy, elems * sizeof(__half)));
    CUDA_CHECK(cudaMemset(dx, 0, elems * sizeof(__half)));
    CUDA_CHECK(cudaMemset(dw, 0, D * sizeof(__half)));

    auto st = benchmark_kernel([&]() { launch_rmsnorm(dx, dw, dy, R, D, eps, v); },
                               opt.warmup, opt.iters, true);
    print_bw_report("8192x4096 FP16 (128 MiB)", st, 2.0 * elems * sizeof(__half));

    CUDA_CHECK(cudaFree(dx));
    CUDA_CHECK(cudaFree(dw));
    CUDA_CHECK(cudaFree(dy));
    return all_pass;
}

int main(int argc, char** argv) {
    CliOptions opt = parse_cli(argc, argv);
    printf("=== 06 FP16 RMSNorm ===\n");
    bool ok = true;
    if (opt.all_versions) {
        for (int v = 0; v < rmsnorm_num_versions(); ++v) {
            if (!test_version(v, opt)) ok = false;
        }
    } else {
        ok = test_version(opt.version, opt);
    }
    return ok ? 0 : 1;
}
