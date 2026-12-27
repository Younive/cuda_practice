#include "cuda_utils.cuh"
#include "kernel.cuh"

static void cpu_gqa_decode(const float* Q, const float* K, const float* V, float* O,
                           int B, int H_q, int H_kv, int S_kv, int D) {
    int group = H_q / H_kv;
    double scale = 1.0 / std::sqrt(static_cast<double>(D));
    std::vector<double> scores(S_kv);
    for (int b = 0; b < B; ++b) {
        for (int hq = 0; hq < H_q; ++hq) {
            int hkv = hq / group;
            const float* q = Q + (static_cast<size_t>(b) * H_q + hq) * D;
            const float* kh = K + (static_cast<size_t>(b) * H_kv + hkv) * S_kv * D;
            const float* vh = V + (static_cast<size_t>(b) * H_kv + hkv) * S_kv * D;
            float* o = O + (static_cast<size_t>(b) * H_q + hq) * D;

            double m = -1e30;
            for (int t = 0; t < S_kv; ++t) {
                double dot = 0.0;
                for (int d = 0; d < D; ++d) dot += static_cast<double>(q[d]) * kh[static_cast<size_t>(t) * D + d];
                scores[t] = dot * scale;
                if (scores[t] > m) m = scores[t];
            }
            double sum = 0.0;
            for (int t = 0; t < S_kv; ++t) {
                scores[t] = std::exp(scores[t] - m);
                sum += scores[t];
            }
            for (int d = 0; d < D; ++d) {
                double acc = 0.0;
                for (int t = 0; t < S_kv; ++t) acc += (scores[t] / sum) * vh[static_cast<size_t>(t) * D + d];
                o[d] = static_cast<float>(acc);
            }
        }
    }
}

static bool test_version(int v, const CliOptions& opt) {
    printf("\n--- %s (version %d) ---\n", flash_dec_version_name(v), v);
    bool all_pass = true;

    if (!opt.bench_only) {
        const int cases[][5] = {
            {1, 8, 2, 17, 64},
            {1, 8, 2, 137, 64},
            {2, 16, 4, 513, 128},
        };
        for (const auto& c : cases) {
            int B = c[0], Hq = c[1], Hkv = c[2], Skv = c[3], D = c[4];
            size_t q_sz = static_cast<size_t>(B) * Hq * D;
            size_t kv_sz = static_cast<size_t>(B) * Hkv * Skv * D;
            std::vector<float> hQ(q_sz), hK(kv_sz), hV(kv_sz), hO(q_sz, 0.0f), hRef(q_sz);
            fill_uniform(hQ, -1.0f, 1.0f, Skv * 3 + Hq);
            fill_uniform(hK, -1.0f, 1.0f, Skv * 5 + Hkv);
            fill_uniform(hV, -1.0f, 1.0f, Skv * 7 + D);
            cpu_gqa_decode(hQ.data(), hK.data(), hV.data(), hRef.data(), B, Hq, Hkv, Skv, D);

            float *dQ, *dK, *dV, *dO;
            void* dWS = nullptr;
            size_t ws_bytes = flash_decoding_workspace_bytes(B, Hq, Skv, D);
            CUDA_CHECK(cudaMalloc(&dQ, q_sz * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&dK, kv_sz * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&dV, kv_sz * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&dO, q_sz * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&dWS, ws_bytes));
            CUDA_CHECK(cudaMemcpy(dQ, hQ.data(), q_sz * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dK, hK.data(), kv_sz * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dV, hV.data(), kv_sz * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(dO, 0, q_sz * sizeof(float)));

            launch_flash_decoding(dQ, dK, dV, dO, dWS, B, Hq, Hkv, Skv, D, v);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(hO.data(), dO, q_sz * sizeof(float), cudaMemcpyDeviceToHost));

            char name[48];
            snprintf(name, sizeof(name), "B%d Hq%d/Hkv%d S%d D%d", B, Hq, Hkv, Skv, D);
            if (!print_check(name, check_close(hO.data(), hRef.data(), q_sz, 1e-4f, 1e-3f))) {
                all_pass = false;
            }
            CUDA_CHECK(cudaFree(dQ)); CUDA_CHECK(cudaFree(dK));
            CUDA_CHECK(cudaFree(dV)); CUDA_CHECK(cudaFree(dO)); CUDA_CHECK(cudaFree(dWS));
        }
    }

    // Benchmark: B=2, Hq=16, Hkv=4, S_kv=8192, D=128 -> 64 MiB unique KV cache
    int B = 2, Hq = 16, Hkv = 4, Skv = 8192, D = 128;
    size_t q_sz = static_cast<size_t>(B) * Hq * D;
    size_t kv_sz = static_cast<size_t>(B) * Hkv * Skv * D;
    size_t ws_bytes = flash_decoding_workspace_bytes(B, Hq, Skv, D);
    float *dQ, *dK, *dV, *dO;
    void* dWS = nullptr;
    CUDA_CHECK(cudaMalloc(&dQ, q_sz * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dK, kv_sz * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dV, kv_sz * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dO, q_sz * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dWS, ws_bytes));
    CUDA_CHECK(cudaMemset(dQ, 0, q_sz * sizeof(float)));
    CUDA_CHECK(cudaMemset(dK, 0, kv_sz * sizeof(float)));
    CUDA_CHECK(cudaMemset(dV, 0, kv_sz * sizeof(float)));

    auto st = benchmark_kernel(
        [&]() { launch_flash_decoding(dQ, dK, dV, dO, dWS, B, Hq, Hkv, Skv, D, v); },
        opt.warmup, opt.iters, true);
    // Algorithmic minimum traffic = 2 * kv_sz * 4 (K + V read once per KV head)
    print_bw_report("GQA S=8192 (64 MiB KV)", st, 2.0 * kv_sz * sizeof(float));

    CUDA_CHECK(cudaFree(dQ)); CUDA_CHECK(cudaFree(dK));
    CUDA_CHECK(cudaFree(dV)); CUDA_CHECK(cudaFree(dO)); CUDA_CHECK(cudaFree(dWS));
    return all_pass;
}

int main(int argc, char** argv) {
    CliOptions opt = parse_cli(argc, argv);
    printf("=== 12 FlashDecoding (GQA KV-Cache) ===\n");
    bool ok = true;
    if (opt.all_versions) {
        for (int v = 0; v < flash_dec_num_versions(); ++v) {
            if (!test_version(v, opt)) ok = false;
        }
    } else {
        ok = test_version(opt.version, opt);
    }
    return ok ? 0 : 1;
}
