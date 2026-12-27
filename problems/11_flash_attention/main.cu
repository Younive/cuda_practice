#include "cuda_utils.cuh"
#include "kernel.cuh"

static void cpu_attention(const float* Q, const float* K, const float* V, float* O,
                          int B, int H, int N, int D, bool causal) {
    double scale = 1.0 / std::sqrt(static_cast<double>(D));
    std::vector<double> scores(N);
    for (int bh = 0; bh < B * H; ++bh) {
        size_t base = static_cast<size_t>(bh) * N * D;
        for (int i = 0; i < N; ++i) {
            int max_j = causal ? (i + 1) : N;
            double m = -1e30;
            for (int j = 0; j < max_j; ++j) {
                double dot = 0.0;
                for (int d = 0; d < D; ++d)
                    dot += static_cast<double>(Q[base + i * D + d]) * K[base + j * D + d];
                scores[j] = dot * scale;
                if (scores[j] > m) m = scores[j];
            }
            double sum = 0.0;
            for (int j = 0; j < max_j; ++j) {
                scores[j] = std::exp(scores[j] - m);
                sum += scores[j];
            }
            for (int d = 0; d < D; ++d) {
                double acc = 0.0;
                for (int j = 0; j < max_j; ++j)
                    acc += (scores[j] / sum) * V[base + j * D + d];
                O[base + i * D + d] = static_cast<float>(acc);
            }
        }
    }
}

static bool test_version(int v, const CliOptions& opt) {
    printf("\n--- %s (version %d) ---\n", flash_attn_version_name(v), v);
    bool all_pass = true;

    if (!opt.bench_only) {
        struct Cfg { int B, H, N, D; bool causal; };
        const Cfg cases[] = {
            {1, 2, 64, 64, false},
            {1, 2, 64, 64, true},
            {2, 4, 131, 64, false},
            {2, 4, 131, 64, true},
            {1, 2, 256, 64, true},
        };
        for (const auto& c : cases) {
            size_t elems = static_cast<size_t>(c.B) * c.H * c.N * c.D;
            std::vector<float> hQ(elems), hK(elems), hV(elems), hO(elems, 0.0f), hRef(elems);
            fill_uniform(hQ, -1.0f, 1.0f, c.N * 3 + (c.causal ? 1 : 0));
            fill_uniform(hK, -1.0f, 1.0f, c.N * 5 + 2);
            fill_uniform(hV, -1.0f, 1.0f, c.N * 7 + 3);
            cpu_attention(hQ.data(), hK.data(), hV.data(), hRef.data(), c.B, c.H, c.N, c.D, c.causal);

            float *dQ, *dK, *dV, *dO;
            CUDA_CHECK(cudaMalloc(&dQ, elems * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&dK, elems * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&dV, elems * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&dO, elems * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(dQ, hQ.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dK, hK.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dV, hV.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(dO, 0, elems * sizeof(float)));

            launch_flash_attention(dQ, dK, dV, dO, c.B, c.H, c.N, c.D, c.causal, v);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(hO.data(), dO, elems * sizeof(float), cudaMemcpyDeviceToHost));

            char name[48];
            snprintf(name, sizeof(name), "B%d H%d N%d D%d %s",
                     c.B, c.H, c.N, c.D, c.causal ? "causal" : "full");
            if (!print_check(name, check_close(hO.data(), hRef.data(), elems, 1e-4f, 1e-3f))) {
                all_pass = false;
            }
            CUDA_CHECK(cudaFree(dQ)); CUDA_CHECK(cudaFree(dK));
            CUDA_CHECK(cudaFree(dV)); CUDA_CHECK(cudaFree(dO));
        }
    }

    // Benchmarks (safe for 4 GiB VRAM)
    struct BenchCfg { int B, H, N, D; bool causal; };
    const BenchCfg bcases[] = {
        {2, 8, 1024, 64, false},
        {2, 8, 1024, 64, true},
        {2, 8, 2048, 64, true},
    };
    for (const auto& c : bcases) {
        size_t elems = static_cast<size_t>(c.B) * c.H * c.N * c.D;
        float *dQ, *dK, *dV, *dO;
        CUDA_CHECK(cudaMalloc(&dQ, elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dK, elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dV, elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dO, elems * sizeof(float)));
        CUDA_CHECK(cudaMemset(dQ, 0, elems * sizeof(float)));
        CUDA_CHECK(cudaMemset(dK, 0, elems * sizeof(float)));
        CUDA_CHECK(cudaMemset(dV, 0, elems * sizeof(float)));

        auto st = benchmark_kernel(
            [&]() { launch_flash_attention(dQ, dK, dV, dO, c.B, c.H, c.N, c.D, c.causal, v); },
            opt.warmup, opt.iters, false);
        double flops = 4.0 * c.B * c.H * static_cast<double>(c.N) * c.N * c.D;
        if (c.causal) flops *= 0.5;
        char label[48];
        snprintf(label, sizeof(label), "FA N=%d D=%d %s", c.N, c.D, c.causal ? "causal" : "full");
        print_compute_report(label, st, flops);

        CUDA_CHECK(cudaFree(dQ)); CUDA_CHECK(cudaFree(dK));
        CUDA_CHECK(cudaFree(dV)); CUDA_CHECK(cudaFree(dO));
    }
    return all_pass;
}

int main(int argc, char** argv) {
    CliOptions opt = parse_cli(argc, argv);
    printf("=== 11 FlashAttention Forward ===\n");
    bool ok = true;
    if (opt.all_versions) {
        for (int v = 0; v < flash_attn_num_versions(); ++v) {
            if (!test_version(v, opt)) ok = false;
        }
    } else {
        ok = test_version(opt.version, opt);
    }
    return ok ? 0 : 1;
}
