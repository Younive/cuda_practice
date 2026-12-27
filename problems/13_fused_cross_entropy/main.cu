#include "cuda_utils.cuh"
#include "kernel.cuh"

static void cpu_cross_entropy(const float* logits, const int32_t* targets,
                              float* losses, int M, int V) {
    for (int r = 0; r < M; ++r) {
        int t = targets[r];
        if (t < 0 || t >= V) {
            losses[r] = 0.0f;
            continue;
        }
        const float* row = logits + static_cast<size_t>(r) * V;
        double m = row[0];
        for (int v = 1; v < V; ++v) m = std::max(m, static_cast<double>(row[v]));
        double sum = 0.0;
        for (int v = 0; v < V; ++v) sum += std::exp(static_cast<double>(row[v]) - m);
        double lse = std::log(sum) + m;
        losses[r] = static_cast<float>(lse - static_cast<double>(row[t]));
    }
}

static bool test_version(int v, const CliOptions& opt) {
    printf("\n--- %s (version %d) ---\n", cross_entropy_version_name(v), v);
    bool all_pass = true;

    if (!opt.bench_only) {
        const int shapes[][2] = {{16, 17}, {32, 513}, {64, 4096}, {16, 32000}};
        for (const auto& s : shapes) {
            int M = s[0], V = s[1];
            size_t elems = static_cast<size_t>(M) * V;
            std::vector<float> hLogits(elems), hLoss(M, -1.0f), hRef(M);
            std::vector<int32_t> hTargets(M);
            fill_uniform(hLogits, -8.0f, 8.0f, M * 23 + V);
            std::mt19937 rng(M * 7 + V);
            std::uniform_int_distribution<int> dist(0, V - 1);
            for (int r = 0; r < M; ++r) hTargets[r] = (r % 7 == 0) ? -100 : dist(rng);

            cpu_cross_entropy(hLogits.data(), hTargets.data(), hRef.data(), M, V);

            float *dLogits, *dLoss;
            int32_t* dTargets;
            CUDA_CHECK(cudaMalloc(&dLogits, elems * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&dTargets, M * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&dLoss, M * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(dLogits, hLogits.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dTargets, hTargets.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(dLoss, 0, M * sizeof(float)));

            launch_fused_cross_entropy(dLogits, dTargets, dLoss, M, V, v);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(hLoss.data(), dLoss, M * sizeof(float), cudaMemcpyDeviceToHost));

            char name[48];
            snprintf(name, sizeof(name), "M=%d V=%d", M, V);
            if (!print_check(name, check_close(hLoss.data(), hRef.data(), M, 1e-4f, 1e-4f))) {
                all_pass = false;
            }
            CUDA_CHECK(cudaFree(dLogits));
            CUDA_CHECK(cudaFree(dTargets));
            CUDA_CHECK(cudaFree(dLoss));
        }
    }

    int M = 1024, V = 32000;
    size_t elems = static_cast<size_t>(M) * V;
    std::vector<int32_t> hTargets(M, 42);
    float *dLogits, *dLoss;
    int32_t* dTargets;
    CUDA_CHECK(cudaMalloc(&dLogits, elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dTargets, M * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&dLoss, M * sizeof(float)));
    CUDA_CHECK(cudaMemset(dLogits, 0, elems * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dTargets, hTargets.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice));

    auto st = benchmark_kernel([&]() { launch_fused_cross_entropy(dLogits, dTargets, dLoss, M, V, v); },
                               opt.warmup, opt.iters, true);
    print_bw_report("CE 1024x32000 (125 MiB R)", st, static_cast<double>(elems) * sizeof(float));

    CUDA_CHECK(cudaFree(dLogits));
    CUDA_CHECK(cudaFree(dTargets));
    CUDA_CHECK(cudaFree(dLoss));
    return all_pass;
}

int main(int argc, char** argv) {
    CliOptions opt = parse_cli(argc, argv);
    printf("=== 13 Fused Cross-Entropy Loss ===\n");
    bool ok = true;
    if (opt.all_versions) {
        for (int v = 0; v < cross_entropy_num_versions(); ++v) {
            if (!test_version(v, opt)) ok = false;
        }
    } else {
        ok = test_version(opt.version, opt);
    }
    return ok ? 0 : 1;
}
