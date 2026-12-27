#include "kernel.cuh"
#include "cuda_utils.cuh"
#include <mma.h>

using namespace nvcuda;

int gemm_fp16_num_versions() { return 3; }

const char* gemm_fp16_version_name(int version) {
    switch (version) {
        case 0: return "v0_wmma_16x16x16";
        case 1: return "v1_ptx_mma_ldmatrix";
        case 2: return "v2_ptx_mma_cp_async_swizzle";
        default: return "unknown";
    }
}

// v0: Simple WMMA (4 warps per block = 2x2 warps -> 32x32 output tile, 16x16x16 WMMA)
__global__ void hgemm_v0_wmma_kernel(const __half* __restrict__ A,
                                     const __half* __restrict__ B,
                                     __half* __restrict__ C,
                                     int M, int N, int K) {
    int warp_id = threadIdx.x >> 5;
    int warp_m = warp_id / 2;
    int warp_n = warp_id % 2;

    int row = blockIdx.y * 32 + warp_m * 16;
    int col = blockIdx.x * 32 + warp_n * 16;
    if (row >= M || col >= N) return;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    for (int k = 0; k < K; k += 16) {
        wmma::load_matrix_sync(a_frag, A + static_cast<size_t>(row) * K + k, K);
        wmma::load_matrix_sync(b_frag, B + static_cast<size_t>(k) * N + col, N);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }

    __shared__ float smem_out[4][256];
    wmma::store_matrix_sync(smem_out[warp_id], c_frag, 16, wmma::mem_row_major);
    __syncwarp();

    int lane = threadIdx.x & 31;
    for (int i = lane; i < 256; i += 32) {
        int r = i / 16;
        int c = i % 16;
        if (row + r < M && col + c < N) {
            C[static_cast<size_t>(row + r) * N + (col + c)] = __float2half(smem_out[warp_id][i]);
        }
    }
}

// PTX helpers for sm_86
__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                            const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                                  const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_f32(float& d0, float& d1, float& d2, float& d3,
                                                 uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_ptr));
}

// v1: PTX mma.sync.m16n8k16 + ldmatrix (BM=128, BN=128, BK=32, 8 warps = 4x2, warp tile = 32x64)
__global__ void hgemm_v1_ptx_mma_kernel(const __half* __restrict__ A,
                                        const __half* __restrict__ B,
                                        __half* __restrict__ C,
                                        int M, int N, int K) {
    constexpr int BM = 128, BN = 128, BK = 32;
    constexpr int AS_STRIDE = BK + 8; // +8 halfs eliminates bank conflicts on ldmatrix
    constexpr int BS_STRIDE = BN + 8;

    __shared__ __half As[BM][AS_STRIDE];
    __shared__ __half Bs[BK][BS_STRIDE];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_m = warp_id / 2; // 0..3 -> 4 * 32 = 128
    int warp_n = warp_id % 2; // 0..1 -> 2 * 64 = 128

    int block_row = blockIdx.y * BM;
    int block_col = blockIdx.x * BN;

    // 2 M-tiles (32) x 8 N-tiles (64) -> 16 m16n8k16 accumulators x 4 floats
    float acc[2][8][4];
    #pragma unroll
    for (int m = 0; m < 2; ++m)
        #pragma unroll
        for (int n = 0; n < 8; ++n)
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[m][n][r] = 0.0f;

    // 256 threads loading 128x32 halfs (512 float4s -> 2 float4/thread)
    // and 32x128 halfs (512 float4s -> 2 float4/thread)
    for (int bk = 0; bk < K; bk += BK) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int idx = tid + s * 256;
            int ar = idx / 4;
            int ac = (idx % 4) * 8;
            if (block_row + ar < M && bk + ac < K) {
                *reinterpret_cast<float4*>(&As[ar][ac]) =
                    *reinterpret_cast<const float4*>(&A[static_cast<size_t>(block_row + ar) * K + bk + ac]);
            } else {
                *reinterpret_cast<float4*>(&As[ar][ac]) = make_float4(0, 0, 0, 0);
            }

            int br = idx / 16;
            int bc = (idx % 16) * 8;
            if (bk + br < K && block_col + bc < N) {
                *reinterpret_cast<float4*>(&Bs[br][bc]) =
                    *reinterpret_cast<const float4*>(&B[static_cast<size_t>(bk + br) * N + block_col + bc]);
            } else {
                *reinterpret_cast<float4*>(&Bs[br][bc]) = make_float4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // K-subtiles: 2 steps of 16
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t fragA[2][4];
            #pragma unroll
            for (int wm = 0; wm < 2; ++wm) {
                int r = warp_m * 32 + wm * 16 + (lane % 16);
                int c = kk + (lane / 16) * 8;
                ldmatrix_x4(fragA[wm][0], fragA[wm][1], fragA[wm][2], fragA[wm][3], &As[r][c]);
            }

            uint32_t fragB[4][4]; // 4 pairs of 16x16 = 8 tiles of 16x8 = 64 cols
            #pragma unroll
            for (int wn = 0; wn < 4; ++wn) {
                int r = kk + (lane % 16);
                int c = warp_n * 64 + wn * 16 + (lane / 16) * 8;
                ldmatrix_x4_trans(fragB[wn][0], fragB[wn][1], fragB[wn][2], fragB[wn][3], &Bs[r][c]);
            }

            #pragma unroll
            for (int wm = 0; wm < 2; ++wm) {
                #pragma unroll
                for (int wn = 0; wn < 4; ++wn) {
                    mma_m16n8k16_f32(acc[wm][wn * 2 + 0][0], acc[wm][wn * 2 + 0][1],
                                     acc[wm][wn * 2 + 0][2], acc[wm][wn * 2 + 0][3],
                                     fragA[wm][0], fragA[wm][1], fragA[wm][2], fragA[wm][3],
                                     fragB[wn][0], fragB[wn][1]);
                    mma_m16n8k16_f32(acc[wm][wn * 2 + 1][0], acc[wm][wn * 2 + 1][1],
                                     acc[wm][wn * 2 + 1][2], acc[wm][wn * 2 + 1][3],
                                     fragA[wm][0], fragA[wm][1], fragA[wm][2], fragA[wm][3],
                                     fragB[wn][2], fragB[wn][3]);
                }
            }
        }
        __syncthreads();
    }

    // Store C directly from MMA accumulator mapping
    int g = lane >> 2;
    int t = lane & 3;
    #pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        int r0 = block_row + warp_m * 32 + wm * 16 + g;
        int r1 = r0 + 8;
        #pragma unroll
        for (int wn = 0; wn < 8; ++wn) {
            int c0 = block_col + warp_n * 64 + wn * 8 + t * 2;
            if (r0 < M && c0 + 1 < N) {
                *reinterpret_cast<__half2*>(&C[static_cast<size_t>(r0) * N + c0]) =
                    __floats2half2_rn(acc[wm][wn][0], acc[wm][wn][1]);
            }
            if (r1 < M && c0 + 1 < N) {
                *reinterpret_cast<__half2*>(&C[static_cast<size_t>(r1) * N + c0]) =
                    __floats2half2_rn(acc[wm][wn][2], acc[wm][wn][3]);
            }
        }
    }
}

// v2: Double-buffered cp.async + XOR-swizzled Bs + padded As
__global__ void __launch_bounds__(256, 2)
hgemm_v2_cp_async_swizzle_kernel(const __half* __restrict__ A,
                                                 const __half* __restrict__ B,
                                                 __half* __restrict__ C,
                                                 int M, int N, int K) {
    constexpr int BM = 128, BN = 128, BK = 32;
    constexpr int AS_STRIDE = BK + 8; // 40 halfs = 80 bytes -> bank-conflict-free ldmatrix
    __shared__ __half As[2][BM][AS_STRIDE];
    __shared__ __half Bs[2][BK][BN]; // 16 float4 chunks/row -> XOR swizzle chunk ^ (row & 7)

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_m = warp_id / 2;
    int warp_n = warp_id % 2;

    int block_row = blockIdx.y * BM;
    int block_col = blockIdx.x * BN;

    float acc[2][8][4];
    #pragma unroll
    for (int m = 0; m < 2; ++m)
        #pragma unroll
        for (int n = 0; n < 8; ++n)
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[m][n][r] = 0.0f;

    int num_tiles = (K + BK - 1) / BK;

    auto issue_tile = [&](int stage, int bk) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int idx = tid + s * 256;
            int ar = idx / 4;
            int ac = (idx % 4) * 8;
            if (block_row + ar < M && bk + ac < K) {
                cp_async_cg_16(&As[stage][ar][ac],
                               &A[static_cast<size_t>(block_row + ar) * K + bk + ac]);
            } else {
                *reinterpret_cast<float4*>(&As[stage][ar][ac]) = make_float4(0, 0, 0, 0);
            }

            int br = idx / 16;
            int bc_chunk = idx % 16;
            int bc = bc_chunk * 8;
            int swz_chunk = bc_chunk ^ (br & 7);
            if (bk + br < K && block_col + bc < N) {
                cp_async_cg_16(&Bs[stage][br][swz_chunk * 8],
                               &B[static_cast<size_t>(bk + br) * N + block_col + bc]);
            } else {
                *reinterpret_cast<float4*>(&Bs[stage][br][swz_chunk * 8]) = make_float4(0, 0, 0, 0);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    if (num_tiles == 0) return;
    issue_tile(0, 0);
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();

    int cur = 0;
    for (int t = 0; t < num_tiles; ++t) {
        int next = cur ^ 1;
        if (t + 1 < num_tiles) {
            issue_tile(next, (t + 1) * BK);
        }

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t fragA[2][4];
            #pragma unroll
            for (int wm = 0; wm < 2; ++wm) {
                int r = warp_m * 32 + wm * 16 + (lane % 16);
                int c = kk + (lane / 16) * 8;
                ldmatrix_x4(fragA[wm][0], fragA[wm][1], fragA[wm][2], fragA[wm][3], &As[cur][r][c]);
            }

            uint32_t fragB[4][4];
            #pragma unroll
            for (int wn = 0; wn < 4; ++wn) {
                int r = kk + (lane % 16);
                int bc_chunk = (warp_n * 64 + wn * 16) / 8 + (lane / 16);
                int swz_chunk = bc_chunk ^ (r & 7);
                ldmatrix_x4_trans(fragB[wn][0], fragB[wn][1], fragB[wn][2], fragB[wn][3],
                                  &Bs[cur][r][swz_chunk * 8]);
            }

            #pragma unroll
            for (int wm = 0; wm < 2; ++wm) {
                #pragma unroll
                for (int wn = 0; wn < 4; ++wn) {
                    mma_m16n8k16_f32(acc[wm][wn * 2 + 0][0], acc[wm][wn * 2 + 0][1],
                                     acc[wm][wn * 2 + 0][2], acc[wm][wn * 2 + 0][3],
                                     fragA[wm][0], fragA[wm][1], fragA[wm][2], fragA[wm][3],
                                     fragB[wn][0], fragB[wn][1]);
                    mma_m16n8k16_f32(acc[wm][wn * 2 + 1][0], acc[wm][wn * 2 + 1][1],
                                     acc[wm][wn * 2 + 1][2], acc[wm][wn * 2 + 1][3],
                                     fragA[wm][0], fragA[wm][1], fragA[wm][2], fragA[wm][3],
                                     fragB[wn][2], fragB[wn][3]);
                }
            }
        }

        if (t + 1 < num_tiles) {
            asm volatile("cp.async.wait_group 0;\n" ::);
            __syncthreads();
            cur = next;
        }
    }

    int g = lane >> 2;
    int t = lane & 3;
    #pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        int r0 = block_row + warp_m * 32 + wm * 16 + g;
        int r1 = r0 + 8;
        #pragma unroll
        for (int wn = 0; wn < 8; ++wn) {
            int c0 = block_col + warp_n * 64 + wn * 8 + t * 2;
            if (r0 < M && c0 + 1 < N) {
                *reinterpret_cast<__half2*>(&C[static_cast<size_t>(r0) * N + c0]) =
                    __floats2half2_rn(acc[wm][wn][0], acc[wm][wn][1]);
            }
            if (r1 < M && c0 + 1 < N) {
                *reinterpret_cast<__half2*>(&C[static_cast<size_t>(r1) * N + c0]) =
                    __floats2half2_rn(acc[wm][wn][2], acc[wm][wn][3]);
            }
        }
    }
}

void launch_gemm_fp16_tc(const __half* A, const __half* B, __half* C,
                         int M, int N, int K, int version) {
    if (version == 0) {
        dim3 block(128); // 4 warps -> 32x32 tile
        dim3 grid((N + 31) / 32, (M + 31) / 32);
        hgemm_v0_wmma_kernel<<<grid, block>>>(A, B, C, M, N, K);
    } else if (version == 1) {
        dim3 block(256); // 8 warps -> 128x128 tile
        dim3 grid((N + 127) / 128, (M + 127) / 128);
        hgemm_v1_ptx_mma_kernel<<<grid, block>>>(A, B, C, M, N, K);
    } else if (version == 2) {
        dim3 block(256);
        dim3 grid((N + 127) / 128, (M + 127) / 128);
        hgemm_v2_cp_async_swizzle_kernel<<<grid, block>>>(A, B, C, M, N, K);
    } else {
        fprintf(stderr, "Unknown version %d\n", version);
        std::exit(EXIT_FAILURE);
    }
}
