#include "cuda_utils.cuh"
#include "kernel.cuh"

static void cpu_layernorm(const float* x, const float* gamma, const float* beta,
                          float* y, int R, int D, float eps) {
    for (int r = 0; r < R; ++r) {
        const float* xr = x + static_cast<size_t>(r) * D;
        float* yr = y + static_cast<size_t>(r) * D;
        double mean = 0.0;
        for (int d = 0; d < D; ++d) mean += xr[d];
        mean /= D;
        double var = 0.0;
        for (int d = 0; d < D; ++d) {
            double diff = xr[d] - mean;
            var += diff * diff;
        }
        var /= D;
        double inv_std = 1.0 / std::sqrt(var + eps);
        for (int d = 0; d < D; ++d) {
            yr[d] = static_cast<float>((xr[d] - mean) * inv_std * gamma[d] + beta[d]);
        }
    }
}

static bool test_version(int v, const CliOptions& opt) {
    printf("\n--- %s (version %d) ---\n", layernorm_version_name(v), v);
    bool all_pass = true;
    const float eps = 1e-5f;

    if (!opt.bench_only) {
        const int shapes[][2] = {{16, 1}, {32, 33}, {64, 768}, {64, 1025}, {128, 2048}, {64, 4096}};
        for (const auto& s : shapes) {
            int R = s[0], D = s[1];
            size_t elems = static_cast<size_t>(R) * D;
            std::vector<float> hx(elems), hg(D), hb(D), hy(elems, 0.0f), href(elems);
            // Offset mean to test numerical stability (Welford vs naive E[x^2]-E[x]^2)
            fill_normal(hx, 50.0f, 2.0f, R * 13 + D);
            fill_uniform(hg, 0.5f, 1.5f, D + 1);
            fill_uniform(hb, -0.5f, 0.5f, D + 2);
            cpu_layernorm(hx.data(), hg.data(), hb.data(), href.data(), R, D, eps);

            float *dx, *dg, *db, *dy;
            CUDA_CHECK(cudaMalloc(&dx, elems * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&dg, D * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&db, D * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&dy, elems * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(dx, hx.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dg, hg.data(), D * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(db, hb.data(), D * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(dy, 0, elems * sizeof(float)));

            launch_layernorm(dx, dg, db, dy, R, D, eps, v);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(hy.data(), dy, elems * sizeof(float), cudaMemcpyDeviceToHost));

            char name[48];
            snprintf(name, sizeof(name), "%dx%d", R, D);
            if (!print_check(name, check_close(hy.data(), href.data(), elems, 1e-3f, 1e-3f))) {
                all_pass = false;
            }
            CUDA_CHECK(cudaFree(dx));
            CUDA_CHECK(cudaFree(dg));
            CUDA_CHECK(cudaFree(db));
            CUDA_CHECK(cudaFree(dy));
        }
    }

    int R = 4096, D = 4096;
    size_t elems = static_cast<size_t>(R) * D;
    float *dx, *dg, *db, *dy;
    CUDA_CHECK(cudaMalloc(&dx, elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dg, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&db, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dy, elems * sizeof(float)));
    CUDA_CHECK(cudaMemset(dx, 0, elems * sizeof(float)));
    CUDA_CHECK(cudaMemset(dg, 0, D * sizeof(float)));
    CUDA_CHECK(cudaMemset(db, 0, D * sizeof(float)));

    auto st = benchmark_kernel([&]() { launch_layernorm(dx, dg, db, dy, R, D, eps, v); },
                               opt.warmup, opt.iters, true);
    print_bw_report("4096x4096 FP32 (128 MiB)", st, 2.0 * elems * sizeof(float));

    CUDA_CHECK(cudaFree(dx));
    CUDA_CHECK(cudaFree(dg));
    CUDA_CHECK(cudaFree(db));
    CUDA_CHECK(cudaFree(dy));
    return all_pass;
}

int main(int argc, char** argv) {
    CliOptions opt = parse_cli(argc, argv);
    printf("=== 05 Row-Wise LayerNorm ===\n");
    bool ok = true;
    if (opt.all_versions) {
        for (int v = 0; v < layernorm_num_versions(); ++v) {
            if (!test_version(v, opt)) ok = false;
        }
    } else {
        ok = test_version(opt.version, opt);
    }
    return ok ? 0 : 1;
}
