#include "cuda_utils.cuh"
#include "kernel.cuh"

static void cpu_swiglu(const float* g, const float* u, float* o, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        double s = g[i] / (1.0 + std::exp(-static_cast<double>(g[i])));
        o[i] = static_cast<float>(s * u[i]);
    }
}

static void cpu_bias_gelu(const float* x, const float* b, float* o, int R, int D) {
    constexpr double kAlpha = 0.7978845608028654; // sqrt(2/pi)
    for (int r = 0; r < R; ++r) {
        for (int c = 0; c < D; ++c) {
            size_t idx = static_cast<size_t>(r) * D + c;
            double z = static_cast<double>(x[idx]) + static_cast<double>(b[c]);
            double t = std::tanh(kAlpha * (z + 0.044715 * z * z * z));
            o[idx] = static_cast<float>(0.5 * z * (1.0 + t));
        }
    }
}

static bool test_version(int v, const CliOptions& opt) {
    printf("\n--- %s (version %d) ---\n", fused_act_version_name(v), v);
    bool all_pass = true;

    if (!opt.bench_only) {
        // SwiGLU edge cases
        const size_t n_cases[] = {1, 7, 1023, 65537};
        for (size_t n : n_cases) {
            std::vector<float> hg(n), hu(n), ho(n, 0.0f), href(n);
            fill_uniform(hg, -4.0f, 4.0f, 700 + static_cast<uint32_t>(n));
            fill_uniform(hu, -4.0f, 4.0f, 800 + static_cast<uint32_t>(n));
            cpu_swiglu(hg.data(), hu.data(), href.data(), n);

            float *dg, *du, *dout, *dtmp;
            CUDA_CHECK(cudaMalloc(&dg, n * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&du, n * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&dout, n * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&dtmp, n * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(dg, hg.data(), n * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(du, hu.data(), n * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(dout, 0, n * sizeof(float)));

            launch_swiglu(dg, du, dout, dtmp, n, v);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(ho.data(), dout, n * sizeof(float), cudaMemcpyDeviceToHost));

            char name[48];
            snprintf(name, sizeof(name), "SwiGLU N=%zu", n);
            if (!print_check(name, check_close(ho.data(), href.data(), n, 1e-4f, 1e-4f))) all_pass = false;
            CUDA_CHECK(cudaFree(dg)); CUDA_CHECK(cudaFree(du));
            CUDA_CHECK(cudaFree(dout)); CUDA_CHECK(cudaFree(dtmp));
        }

        // Bias+GELU edge cases
        const int bg_cases[][2] = {{16, 33}, {64, 768}, {32, 1024}};
        for (const auto& s : bg_cases) {
            int R = s[0], D = s[1];
            size_t elems = static_cast<size_t>(R) * D;
            std::vector<float> hx(elems), hb(D), ho(elems, 0.0f), href(elems);
            fill_uniform(hx, -3.0f, 3.0f, R * 11 + D);
            fill_uniform(hb, -1.0f, 1.0f, D + 5);
            cpu_bias_gelu(hx.data(), hb.data(), href.data(), R, D);

            float *dx, *db, *dout;
            CUDA_CHECK(cudaMalloc(&dx, elems * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&db, D * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&dout, elems * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(dx, hx.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(db, hb.data(), D * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(dout, 0, elems * sizeof(float)));

            launch_bias_gelu(dx, db, dout, R, D, v);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(ho.data(), dout, elems * sizeof(float), cudaMemcpyDeviceToHost));

            char name[48];
            snprintf(name, sizeof(name), "Bias+GELU %dx%d", R, D);
            if (!print_check(name, check_close(ho.data(), href.data(), elems, 1e-4f, 1e-4f))) all_pass = false;
            CUDA_CHECK(cudaFree(dx)); CUDA_CHECK(cudaFree(db)); CUDA_CHECK(cudaFree(dout));
        }
    }

    // Bench SwiGLU: 2048 x 11008 (LLaMA-7B FFN width)
    {
        size_t n = 2048ULL * 11008;
        float *dg, *du, *dout, *dtmp;
        CUDA_CHECK(cudaMalloc(&dg, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&du, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dout, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dtmp, n * sizeof(float)));
        CUDA_CHECK(cudaMemset(dg, 0, n * sizeof(float)));
        CUDA_CHECK(cudaMemset(du, 0, n * sizeof(float)));

        auto st = benchmark_kernel([&]() { launch_swiglu(dg, du, dout, dtmp, n, v); },
                                   opt.warmup, opt.iters, true);
        // Algorithmic minimum bytes = 3 * n * 4 (gate + up + out)
        print_bw_report("SwiGLU 2048x11008 (alg 3x)", st, 3.0 * n * sizeof(float));
        CUDA_CHECK(cudaFree(dg)); CUDA_CHECK(cudaFree(du));
        CUDA_CHECK(cudaFree(dout)); CUDA_CHECK(cudaFree(dtmp));
    }

    // Bench Bias+GELU: 4096 x 4096
    {
        int R = 4096, D = 4096;
        size_t elems = static_cast<size_t>(R) * D;
        float *dx, *db, *dout;
        CUDA_CHECK(cudaMalloc(&dx, elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&db, D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dout, elems * sizeof(float)));
        CUDA_CHECK(cudaMemset(dx, 0, elems * sizeof(float)));
        CUDA_CHECK(cudaMemset(db, 0, D * sizeof(float)));

        auto st = benchmark_kernel([&]() { launch_bias_gelu(dx, db, dout, R, D, v); },
                                   opt.warmup, opt.iters, true);
        print_bw_report("Bias+GELU 4096x4096", st, 2.0 * elems * sizeof(float));
        CUDA_CHECK(cudaFree(dx)); CUDA_CHECK(cudaFree(db)); CUDA_CHECK(cudaFree(dout));
    }
    return all_pass;
}

int main(int argc, char** argv) {
    CliOptions opt = parse_cli(argc, argv);
    printf("=== 07 Fused Transformer Activations ===\n");
    bool ok = true;
    if (opt.all_versions) {
        for (int v = 0; v < fused_act_num_versions(); ++v) {
            if (!test_version(v, opt)) ok = false;
        }
    } else {
        ok = test_version(opt.version, opt);
    }
    return ok ? 0 : 1;
}
