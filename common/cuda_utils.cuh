#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

// Theoretical peak memory bandwidth of RTX 3050 Ti Laptop GPU (128-bit @ 5501 MHz GDDR6)
constexpr double DEVICE_THEORETICAL_BW_GBS = 176.03;

#define CUDA_CHECK(call)                                                               \
    do {                                                                               \
        cudaError_t err__ = (call);                                                    \
        if (err__ != cudaSuccess) {                                                    \
            fprintf(stderr, "CUDA Error at %s:%d: %s\n", __FILE__, __LINE__,           \
                    cudaGetErrorString(err__));                                        \
            std::exit(EXIT_FAILURE);                                                   \
        }                                                                              \
    } while (0)

#define CUBLAS_CHECK(call)                                                             \
    do {                                                                               \
        cublasStatus_t st__ = (call);                                                  \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                           \
            fprintf(stderr, "cuBLAS Error at %s:%d: code %d\n", __FILE__, __LINE__,    \
                    static_cast<int>(st__));                                           \
            std::exit(EXIT_FAILURE);                                                   \
        }                                                                              \
    } while (0)

struct CliOptions {
    int version = 0;
    int iters = 20;
    int warmup = 5;
    bool bench_only = false;
    bool all_versions = false;
};

inline CliOptions parse_cli(int argc, char** argv) {
    CliOptions opt;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if ((arg == "--version" || arg == "-v") && i + 1 < argc) {
            opt.version = std::atoi(argv[++i]);
        } else if (arg == "--iters" && i + 1 < argc) {
            opt.iters = std::atoi(argv[++i]);
        } else if (arg == "--warmup" && i + 1 < argc) {
            opt.warmup = std::atoi(argv[++i]);
        } else if (arg == "--bench-only") {
            opt.bench_only = true;
        } else if (arg == "--all-versions") {
            opt.all_versions = true;
        } else if (arg == "--help" || arg == "-h") {
            printf("Usage: %s [--version N] [--all-versions] [--iters N] [--warmup N] [--bench-only]\n",
                   argv[0]);
            std::exit(EXIT_SUCCESS);
        }
    }
    return opt;
}

class GpuTimer {
public:
    GpuTimer() {
        CUDA_CHECK(cudaEventCreate(&start_));
        CUDA_CHECK(cudaEventCreate(&stop_));
    }
    ~GpuTimer() {
        cudaEventDestroy(start_);
        cudaEventDestroy(stop_);
    }
    void start(cudaStream_t stream = 0) { CUDA_CHECK(cudaEventRecord(start_, stream)); }
    float stop(cudaStream_t stream = 0) {
        CUDA_CHECK(cudaEventRecord(stop_, stream));
        CUDA_CHECK(cudaEventSynchronize(stop_));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
        return ms;
    }

private:
    cudaEvent_t start_{};
    cudaEvent_t stop_{};
};

// Allocates 16 MiB (> 2 MiB L2 on RTX 3050 Ti) to evict L2 lines before each timed run
class L2Flusher {
public:
    explicit L2Flusher(size_t bytes = 16 * 1024 * 1024) : bytes_(bytes) {
        CUDA_CHECK(cudaMalloc(&buf_, bytes_));
    }
    ~L2Flusher() {
        if (buf_) cudaFree(buf_);
    }
    void flush(cudaStream_t stream = 0) {
        CUDA_CHECK(cudaMemsetAsync(buf_, 0, bytes_, stream));
    }

private:
    void* buf_ = nullptr;
    size_t bytes_ = 0;
};

struct BenchStats {
    float median_ms = 0.0f;
    float min_ms = 0.0f;
    float avg_ms = 0.0f;
};

template <typename Fn>
BenchStats benchmark_kernel(Fn&& fn, int warmup, int iters, bool flush_l2 = true) {
    L2Flusher flusher;
    GpuTimer timer;
    for (int i = 0; i < warmup; ++i) {
        fn();
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> times;
    times.reserve(iters);
    double sum = 0.0;
    for (int i = 0; i < iters; ++i) {
        if (flush_l2) flusher.flush();
        timer.start();
        fn();
        float ms = timer.stop();
        times.push_back(ms);
        sum += ms;
    }
    std::sort(times.begin(), times.end());
    BenchStats s;
    s.min_ms = times.front();
    s.median_ms = times[times.size() / 2];
    s.avg_ms = static_cast<float>(sum / times.size());
    return s;
}

inline void fill_uniform(std::vector<float>& v, float lo, float hi, uint32_t seed = 42) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (float& x : v) x = dist(rng);
}

inline void fill_normal(std::vector<float>& v, float mean, float stddev, uint32_t seed = 42) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(mean, stddev);
    for (float& x : v) x = dist(rng);
}

inline std::vector<__half> fp32_to_fp16(const std::vector<float>& src) {
    std::vector<__half> dst(src.size());
    for (size_t i = 0; i < src.size(); ++i) dst[i] = __float2half(src[i]);
    return dst;
}

inline std::vector<float> fp16_to_fp32(const std::vector<__half>& src) {
    std::vector<float> dst(src.size());
    for (size_t i = 0; i < src.size(); ++i) dst[i] = __half2float(src[i]);
    return dst;
}

struct CheckResult {
    bool passed = true;
    double max_abs_err = 0.0;
    double max_rel_err = 0.0;
    size_t first_bad_idx = 0;
    float got_val = 0.0f;
    float ref_val = 0.0f;
    size_t bad_count = 0;
};

inline CheckResult check_close(const float* got, const float* ref, size_t n,
                               float atol = 1e-4f, float rtol = 1e-4f) {
    CheckResult res;
    for (size_t i = 0; i < n; ++i) {
        float g = got[i];
        float r = ref[i];
        if (!std::isfinite(g)) {
            if (res.passed) {
                res.passed = false;
                res.first_bad_idx = i;
                res.got_val = g;
                res.ref_val = r;
            }
            res.bad_count++;
            continue;
        }
        double abs_err = std::fabs(static_cast<double>(g) - static_cast<double>(r));
        double rel_err = abs_err / (std::fabs(static_cast<double>(r)) + 1e-8);
        if (abs_err > res.max_abs_err) res.max_abs_err = abs_err;
        if (rel_err > res.max_rel_err) res.max_rel_err = rel_err;
        if (abs_err > atol + rtol * std::fabs(static_cast<double>(r))) {
            if (res.passed) {
                res.passed = false;
                res.first_bad_idx = i;
                res.got_val = g;
                res.ref_val = r;
            }
            res.bad_count++;
        }
    }
    return res;
}

inline bool print_check(const char* name, const CheckResult& r) {
    if (r.passed) {
        printf("  [PASS] %-28s max_abs=%.3e  max_rel=%.3e\n",
               name, r.max_abs_err, r.max_rel_err);
    } else {
        printf("  [FAIL] %-28s bad=%zu first_idx=%zu got=%.6g ref=%.6g (max_abs=%.3e)\n",
               name, r.bad_count, r.first_bad_idx, r.got_val, r.ref_val, r.max_abs_err);
    }
    return r.passed;
}

inline void print_bw_report(const char* label, const BenchStats& st, double total_bytes) {
    double bw_gbs = (total_bytes / (st.median_ms * 1e-3)) / 1e9;
    double pct = 100.0 * bw_gbs / DEVICE_THEORETICAL_BW_GBS;
    printf("  [BENCH] %-24s median=%.3f ms (min=%.3f ms) | %.2f GB/s (%.1f%% of %.1f GB/s peak)\n",
           label, st.median_ms, st.min_ms, bw_gbs, pct, DEVICE_THEORETICAL_BW_GBS);
}

inline void print_compute_report(const char* label, const BenchStats& st, double total_flops,
                                 double ref_tflops = 0.0) {
    double tflops = (total_flops / (st.median_ms * 1e-3)) / 1e12;
    if (ref_tflops > 0.0) {
        printf("  [BENCH] %-24s median=%.3f ms (min=%.3f ms) | %.2f TFLOP/s (%.1f%% of cuBLAS %.2f TFLOP/s)\n",
               label, st.median_ms, st.min_ms, tflops, 100.0 * tflops / ref_tflops, ref_tflops);
    } else {
        printf("  [BENCH] %-24s median=%.3f ms (min=%.3f ms) | %.2f TFLOP/s\n",
               label, st.median_ms, st.min_ms, tflops);
    }
}
