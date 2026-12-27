#include "kernel.cuh"
#include "cuda_utils.cuh"

int gemm_fp32_num_versions() { return 5; }

const char* gemm_fp32_version_name(int version) {
    switch (version) {
        case 0: return "v0_naive";
        case 1: return "v1_smem_32x32";
        case 2: return "v2_reg_block_8x8";
        case 3: return "v3_float4_transposed_As";
        case 4: return "v4_double_buf_cp_async";
        default: return "unknown";
    }
}

// v0: Naive
__global__ void sgemm_v0_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                float* __restrict__ C, int M, int N, int K) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
        C[row * N + col] = acc;
    }
}

// v1: 32x32 SMEM tiled
__global__ void sgemm_v1_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                float* __restrict__ C, int M, int N, int K) {
    constexpr int T = 32;
    __shared__ float As[T][T];
    __shared__ float Bs[T][T];

    int row = blockIdx.y * T + threadIdx.y;
    int col = blockIdx.x * T + threadIdx.x;
    float acc = 0.0f;

    for (int bk = 0; bk < K; bk += T) {
        As[threadIdx.y][threadIdx.x] = (row < M && bk + threadIdx.x < K) ? A[row * K + bk + threadIdx.x] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (bk + threadIdx.y < K && col < N) ? B[(bk + threadIdx.y) * N + col] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < T; ++k) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();
    }
    if (row < M && col < N) C[row * N + col] = acc;
}

// v2: 2D register blocking (BM=128, BN=128, BK=8, TM=8, TN=8, 256 threads)
__global__ void sgemm_v2_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                float* __restrict__ C, int M, int N, int K) {
    constexpr int BM = 128, BN = 128, BK = 8, TM = 8, TN = 8;
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];

    int tid = threadIdx.x;
    int tx = tid % 16; // 16 * 8 = 128 cols
    int ty = tid / 16; // 16 * 8 = 128 rows

    int block_row = blockIdx.y * BM;
    int block_col = blockIdx.x * BN;

    float regC[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) regC[i][j] = 0.0f;

    // Each of 256 threads loads 4 elements of A (128x8=1024) and 4 elements of B (8x128=1024)
    for (int bk = 0; bk < K; bk += BK) {
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int idx = tid + step * 256;
            int ar = idx / BK;
            int ac = idx % BK;
            int gr = block_row + ar;
            int gc = bk + ac;
            As[ar][ac] = (gr < M && gc < K) ? A[gr * K + gc] : 0.0f;

            int br = idx / BN;
            int bc = idx % BN;
            int gbr = bk + br;
            int gbc = block_col + bc;
            Bs[br][bc] = (gbr < K && gbc < N) ? B[gbr * N + gbc] : 0.0f;
        }
        __syncthreads();

        float regA[TM], regB[TN];
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            #pragma unroll
            for (int m = 0; m < TM; ++m) regA[m] = As[ty * TM + m][k];
            #pragma unroll
            for (int n = 0; n < TN; ++n) regB[n] = Bs[k][tx * TN + n];
            #pragma unroll
            for (int m = 0; m < TM; ++m)
                #pragma unroll
                for (int n = 0; n < TN; ++n) regC[m][n] = fmaf(regA[m], regB[n], regC[m][n]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        int gr = block_row + ty * TM + m;
        if (gr < M) {
            #pragma unroll
            for (int n = 0; n < TN; ++n) {
                int gc = block_col + tx * TN + n;
                if (gc < N) C[gr * N + gc] = regC[m][n];
            }
        }
    }
}

// v3: float4 vectorized loads/stores + transposed As[BK][BM] (aligned fast path: M,N,K % 4 == 0)
__global__ void sgemm_v3_vec4_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                     float* __restrict__ C, int M, int N, int K) {
    constexpr int BM = 128, BN = 128, BK = 8, TM = 8, TN = 8;
    __shared__ float As[BK][BM];
    __shared__ float Bs[BK][BN];

    int tid = threadIdx.x;
    int tx = tid % 16;
    int ty = tid / 16;

    int block_row = blockIdx.y * BM;
    int block_col = blockIdx.x * BN;

    float regC[TM][TN] = {{0.0f}};

    // A load mapping: 128 rows x 2 float4s = 256 threads -> 1 float4 per thread
    int a_row = tid / 2;
    int a_col4 = (tid % 2) * 4;
    // B load mapping: 8 rows x 32 float4s = 256 threads -> 1 float4 per thread
    int b_row = tid / 32;
    int b_col4 = (tid % 32) * 4;

    for (int bk = 0; bk < K; bk += BK) {
        float4 av = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (block_row + a_row < M && bk + a_col4 < K) {
            av = *reinterpret_cast<const float4*>(&A[(block_row + a_row) * K + bk + a_col4]);
        }
        As[a_col4 + 0][a_row] = av.x;
        As[a_col4 + 1][a_row] = av.y;
        As[a_col4 + 2][a_row] = av.z;
        As[a_col4 + 3][a_row] = av.w;

        float4 bv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (bk + b_row < K && block_col + b_col4 < N) {
            bv = *reinterpret_cast<const float4*>(&B[(bk + b_row) * N + block_col + b_col4]);
        }
        *reinterpret_cast<float4*>(&Bs[b_row][b_col4]) = bv;
        __syncthreads();

        float regA[TM], regB[TN];
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            *reinterpret_cast<float4*>(&regA[0]) = *reinterpret_cast<const float4*>(&As[k][ty * TM + 0]);
            *reinterpret_cast<float4*>(&regA[4]) = *reinterpret_cast<const float4*>(&As[k][ty * TM + 4]);
            *reinterpret_cast<float4*>(&regB[0]) = *reinterpret_cast<const float4*>(&Bs[k][tx * TN + 0]);
            *reinterpret_cast<float4*>(&regB[4]) = *reinterpret_cast<const float4*>(&Bs[k][tx * TN + 4]);
            #pragma unroll
            for (int m = 0; m < TM; ++m)
                #pragma unroll
                for (int n = 0; n < TN; ++n) regC[m][n] = fmaf(regA[m], regB[n], regC[m][n]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        int gr = block_row + ty * TM + m;
        if (gr < M) {
            if (block_col + tx * TN + 7 < N) {
                *reinterpret_cast<float4*>(&C[gr * N + block_col + tx * TN + 0]) =
                    *reinterpret_cast<const float4*>(&regC[m][0]);
                *reinterpret_cast<float4*>(&C[gr * N + block_col + tx * TN + 4]) =
                    *reinterpret_cast<const float4*>(&regC[m][4]);
            } else {
                for (int n = 0; n < TN; ++n) {
                    int gc = block_col + tx * TN + n;
                    if (gc < N) C[gr * N + gc] = regC[m][n];
                }
            }
        }
    }
}

// v4: Double-buffered SMEM + cp.async.cg.shared.global on B tile + register-staged prefetch on A
__device__ __forceinline__ void cp_async_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__global__ void sgemm_v4_cp_async_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                         float* __restrict__ C, int M, int N, int K) {
    constexpr int BM = 128, BN = 128, BK = 8, TM = 8, TN = 8;
    __shared__ float As[2][BK][BM];
    __shared__ float Bs[2][BK][BN];

    int tid = threadIdx.x;
    int tx = tid % 16;
    int ty = tid / 16;
    int block_row = blockIdx.y * BM;
    int block_col = blockIdx.x * BN;

    float regC[TM][TN] = {{0.0f}};

    int a_row = tid / 2;
    int a_col4 = (tid % 2) * 4;
    int b_row = tid / 32;
    int b_col4 = (tid % 32) * 4;

    int num_tiles = K / BK;
    if (num_tiles == 0) return;

    // Prologue: load tile 0 into stage 0
    {
        float4 av = (block_row + a_row < M)
                        ? *reinterpret_cast<const float4*>(&A[(block_row + a_row) * K + a_col4])
                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        As[0][a_col4 + 0][a_row] = av.x;
        As[0][a_col4 + 1][a_row] = av.y;
        As[0][a_col4 + 2][a_row] = av.z;
        As[0][a_col4 + 3][a_row] = av.w;

        if (block_col + b_col4 < N) {
            cp_async_16(&Bs[0][b_row][b_col4], &B[b_row * N + block_col + b_col4]);
        } else {
            *reinterpret_cast<float4*>(&Bs[0][b_row][b_col4]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        asm volatile("cp.async.commit_group;\n" ::);
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
    }

    int cur = 0;
    for (int t = 0; t < num_tiles; ++t) {
        int next = cur ^ 1;
        float4 av_next = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (t + 1 < num_tiles) {
            int next_bk = (t + 1) * BK;
            if (block_row + a_row < M) {
                av_next = *reinterpret_cast<const float4*>(&A[(block_row + a_row) * K + next_bk + a_col4]);
            }
            if (block_col + b_col4 < N) {
                cp_async_16(&Bs[next][b_row][b_col4], &B[(next_bk + b_row) * N + block_col + b_col4]);
            } else {
                *reinterpret_cast<float4*>(&Bs[next][b_row][b_col4]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            asm volatile("cp.async.commit_group;\n" ::);
        }

        // Compute current tile while next B tile streams via cp.async
        float regA[TM], regB[TN];
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            *reinterpret_cast<float4*>(&regA[0]) = *reinterpret_cast<const float4*>(&As[cur][k][ty * TM + 0]);
            *reinterpret_cast<float4*>(&regA[4]) = *reinterpret_cast<const float4*>(&As[cur][k][ty * TM + 4]);
            *reinterpret_cast<float4*>(&regB[0]) = *reinterpret_cast<const float4*>(&Bs[cur][k][tx * TN + 0]);
            *reinterpret_cast<float4*>(&regB[4]) = *reinterpret_cast<const float4*>(&Bs[cur][k][tx * TN + 4]);
            #pragma unroll
            for (int m = 0; m < TM; ++m)
                #pragma unroll
                for (int n = 0; n < TN; ++n) regC[m][n] = fmaf(regA[m], regB[n], regC[m][n]);
        }

        if (t + 1 < num_tiles) {
            As[next][a_col4 + 0][a_row] = av_next.x;
            As[next][a_col4 + 1][a_row] = av_next.y;
            As[next][a_col4 + 2][a_row] = av_next.z;
            As[next][a_col4 + 3][a_row] = av_next.w;
            asm volatile("cp.async.wait_group 0;\n" ::);
            __syncthreads();
            cur = next;
        }
    }

    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        int gr = block_row + ty * TM + m;
        if (gr < M) {
            if (block_col + tx * TN + 7 < N) {
                *reinterpret_cast<float4*>(&C[gr * N + block_col + tx * TN + 0]) =
                    *reinterpret_cast<const float4*>(&regC[m][0]);
                *reinterpret_cast<float4*>(&C[gr * N + block_col + tx * TN + 4]) =
                    *reinterpret_cast<const float4*>(&regC[m][4]);
            } else {
                for (int n = 0; n < TN; ++n) {
                    int gc = block_col + tx * TN + n;
                    if (gc < N) C[gr * N + gc] = regC[m][n];
                }
            }
        }
    }
}

void launch_gemm_fp32(const float* A, const float* B, float* C, int M, int N, int K, int version) {
    if (version == 0) {
        dim3 block(16, 16);
        dim3 grid((N + 15) / 16, (M + 15) / 16);
        sgemm_v0_kernel<<<grid, block>>>(A, B, C, M, N, K);
    } else if (version == 1) {
        dim3 block(32, 32);
        dim3 grid((N + 31) / 32, (M + 31) / 32);
        sgemm_v1_kernel<<<grid, block>>>(A, B, C, M, N, K);
    } else if (version == 2) {
        dim3 block(256);
        dim3 grid((N + 127) / 128, (M + 127) / 128);
        sgemm_v2_kernel<<<grid, block>>>(A, B, C, M, N, K);
    } else if (version == 3) {
        dim3 block(256);
        dim3 grid((N + 127) / 128, (M + 127) / 128);
        if ((M % 4 == 0) && (N % 4 == 0) && (K % 8 == 0)) {
            sgemm_v3_vec4_kernel<<<grid, block>>>(A, B, C, M, N, K);
        } else {
            sgemm_v2_kernel<<<grid, block>>>(A, B, C, M, N, K);
        }
    } else if (version == 4) {
        dim3 block(256);
        dim3 grid((N + 127) / 128, (M + 127) / 128);
        if ((M % 4 == 0) && (N % 4 == 0) && (K % 8 == 0)) {
            sgemm_v4_cp_async_kernel<<<grid, block>>>(A, B, C, M, N, K);
        } else {
            sgemm_v2_kernel<<<grid, block>>>(A, B, C, M, N, K);
        }
    } else {
        fprintf(stderr, "Unknown version %d\n", version);
        std::exit(EXIT_FAILURE);
    }
}
