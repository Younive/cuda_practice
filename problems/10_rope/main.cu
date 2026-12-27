#include "cuda_utils.cuh"
#include "kernel.cuh"

static void build_cos_sin(std::vector<float>& cos_t, std::vector<float>& sin_t, int S, int D) {
    int half = D / 2;
    cos_t.resize(static_cast<size_t>(S) * half);
    sin_t.resize(static_cast<size_t>(S) * half);
    for (int s = 0; s < S; ++s) {
        for (int i = 0; i < half; ++i) {
            double freq = 1.0 / std::pow(10000.0, (2.0 * i) / D);
            double angle = s * freq;
            cos_t[static_cast<size_t>(s) * half + i] = static_cast<float>(std::cos(angle));
            sin_t[static_cast<size_t>(s) * half + i] = static_cast<float>(std::sin(angle));
        }
    }
}

static void cpu_rope_tensor(std::vector<float>& X, const std::vector<float>& cos_t,
                            const std::vector<float>& sin_t, int B, int S, int H, int D) {
    int half = D / 2;
    for (int b = 0; b < B; ++b) {
        for (int s = 0; s < S; ++s) {
            for (int h = 0; h < H; ++h) {
                size_t base = ((static_cast<size_t>(b) * S + s) * H + h) * D;
                for (int i = 0; i < half; ++i) {
                    float c = cos_t[static_cast<size_t>(s) * half + i];
                    float sn = sin_t[static_cast<size_t>(s) * half + i];
                    float x0 = X[base + i];
                    float x1 = X[base + i + half];
                    X[base + i] = x0 * c - x1 * sn;
                    X[base + i + half] = x1 * c + x0 * sn;
                }
            }
        }
    }
}

static bool test_version(int v, const CliOptions& opt) {
    printf("\n--- %s (version %d) ---\n", rope_version_name(v), v);
    bool all_pass = true;

    if (!opt.bench_only) {
        const int cases[][5] = {
            {1, 17, 4, 2, 64},
            {2, 129, 8, 4, 128},
            {2, 64, 16, 4, 96},
        };
        for (const auto& cfg : cases) {
            int B = cfg[0], S = cfg[1], Hq = cfg[2], Hkv = cfg[3], D = cfg[4];
            size_t q_sz = static_cast<size_t>(B) * S * Hq * D;
            size_t k_sz = static_cast<size_t>(B) * S * Hkv * D;
            std::vector<float> hQ(q_sz), hK(k_sz), hCos, hSin;
            fill_uniform(hQ, -2.0f, 2.0f, S * 7 + Hq);
            fill_uniform(hK, -2.0f, 2.0f, S * 11 + Hkv);
            build_cos_sin(hCos, hSin, S, D);

            auto hQ_ref = hQ;
            auto hK_ref = hK;
            cpu_rope_tensor(hQ_ref, hCos, hSin, B, S, Hq, D);
            cpu_rope_tensor(hK_ref, hCos, hSin, B, S, Hkv, D);

            float *dQ, *dK, *dCos, *dSin;
            CUDA_CHECK(cudaMalloc(&dQ, q_sz * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&dK, k_sz * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&dCos, hCos.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&dSin, hSin.size() * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(dQ, hQ.data(), q_sz * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dK, hK.data(), k_sz * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dCos, hCos.data(), hCos.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dSin, hSin.data(), hSin.size() * sizeof(float), cudaMemcpyHostToDevice));

            launch_rope(dQ, dK, dCos, dSin, B, S, Hq, Hkv, D, v);
            CUDA_CHECK(cudaGetLastError());

            CUDA_CHECK(cudaMemcpy(hQ.data(), dQ, q_sz * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hK.data(), dK, k_sz * sizeof(float), cudaMemcpyDeviceToHost));

            char nameQ[48], nameK[48];
            snprintf(nameQ, sizeof(nameQ), "Q[%d,%d,%d,%d]", B, S, Hq, D);
            snprintf(nameK, sizeof(nameK), "K[%d,%d,%d,%d]", B, S, Hkv, D);
            if (!print_check(nameQ, check_close(hQ.data(), hQ_ref.data(), q_sz, 1e-5f, 1e-4f))) all_pass = false;
            if (!print_check(nameK, check_close(hK.data(), hK_ref.data(), k_sz, 1e-5f, 1e-4f))) all_pass = false;

            CUDA_CHECK(cudaFree(dQ)); CUDA_CHECK(cudaFree(dK));
            CUDA_CHECK(cudaFree(dCos)); CUDA_CHECK(cudaFree(dSin));
        }
    }

    int B = 4, S = 2048, Hq = 16, Hkv = 4, D = 128;
    size_t q_sz = static_cast<size_t>(B) * S * Hq * D;
    size_t k_sz = static_cast<size_t>(B) * S * Hkv * D;
    size_t cs_sz = static_cast<size_t>(S) * (D / 2);
    float *dQ, *dK, *dCos, *dSin;
    CUDA_CHECK(cudaMalloc(&dQ, q_sz * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dK, k_sz * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dCos, cs_sz * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dSin, cs_sz * sizeof(float)));
    CUDA_CHECK(cudaMemset(dQ, 0, q_sz * sizeof(float)));
    CUDA_CHECK(cudaMemset(dK, 0, k_sz * sizeof(float)));
    CUDA_CHECK(cudaMemset(dCos, 0, cs_sz * sizeof(float)));
    CUDA_CHECK(cudaMemset(dSin, 0, cs_sz * sizeof(float)));

    auto st = benchmark_kernel([&]() { launch_rope(dQ, dK, dCos, dSin, B, S, Hq, Hkv, D, v); },
                               opt.warmup, opt.iters, true);
    print_bw_report("RoPE Q+K (160 MiB R+W)", st, 2.0 * (q_sz + k_sz) * sizeof(float));

    CUDA_CHECK(cudaFree(dQ)); CUDA_CHECK(cudaFree(dK));
    CUDA_CHECK(cudaFree(dCos)); CUDA_CHECK(cudaFree(dSin));
    return all_pass;
}

int main(int argc, char** argv) {
    CliOptions opt = parse_cli(argc, argv);
    printf("=== 10 Fused RoPE ===\n");
    bool ok = true;
    if (opt.all_versions) {
        for (int v = 0; v < rope_num_versions(); ++v) {
            if (!test_version(v, opt)) ok = false;
        }
    } else {
        ok = test_version(opt.version, opt);
    }
    return ok ? 0 : 1;
}
