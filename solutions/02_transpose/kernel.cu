#include "kernel.cuh"
#include "cuda_utils.cuh"

int transpose_num_versions() { return 4; }

const char* transpose_version_name(int version) {
    switch (version) {
        case 0: return "v0_naive";
        case 1: return "v1_smem_tiled";
        case 2: return "v2_smem_padded";
        case 3: return "v3_smem_xor_swizzle";
        default: return "unknown";
    }
}

__global__ void transpose_v0_kernel(const float* __restrict__ A,
                                    float* __restrict__ B, int M, int N) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        B[static_cast<size_t>(col) * M + row] = A[static_cast<size_t>(row) * N + col];
    }
}

template <int PAD>
__global__ void transpose_tiled_kernel(const float* __restrict__ A,
                                       float* __restrict__ B, int M, int N) {
    constexpr int TILE = 32;
    constexpr int BLOCK_ROWS = 8;
    __shared__ float tile[TILE][TILE + PAD];

    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;

    #pragma unroll
    for (int j = 0; j < TILE; j += BLOCK_ROWS) {
        if ((y + j) < M && x < N) {
            tile[threadIdx.y + j][threadIdx.x] = A[static_cast<size_t>(y + j) * N + x];
        }
    }
    __syncthreads();

    int out_x = blockIdx.y * TILE + threadIdx.x; // column in B (0..M-1)
    int out_y = blockIdx.x * TILE + threadIdx.y; // row in B (0..N-1)

    #pragma unroll
    for (int j = 0; j < TILE; j += BLOCK_ROWS) {
        if ((out_y + j) < N && out_x < M) {
            B[static_cast<size_t>(out_y + j) * M + out_x] = tile[threadIdx.x][threadIdx.y + j];
        }
    }
}

__global__ void transpose_xor_kernel(const float* __restrict__ A,
                                     float* __restrict__ B, int M, int N) {
    constexpr int TILE = 32;
    constexpr int BLOCK_ROWS = 8;
    __shared__ float tile[TILE][TILE];

    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;

    #pragma unroll
    for (int j = 0; j < TILE; j += BLOCK_ROWS) {
        int r = threadIdx.y + j;
        if ((y + j) < M && x < N) {
            tile[r][threadIdx.x ^ r] = A[static_cast<size_t>(y + j) * N + x];
        }
    }
    __syncthreads();

    int out_x = blockIdx.y * TILE + threadIdx.x;
    int out_y = blockIdx.x * TILE + threadIdx.y;

    #pragma unroll
    for (int j = 0; j < TILE; j += BLOCK_ROWS) {
        int c = threadIdx.y + j;
        if ((out_y + j) < N && out_x < M) {
            B[static_cast<size_t>(out_y + j) * M + out_x] = tile[threadIdx.x][c ^ threadIdx.x];
        }
    }
}

void launch_transpose(const float* A, float* B, int M, int N, int version) {
    if (version == 0) {
        dim3 block(32, 8);
        dim3 grid((N + 31) / 32, (M + 7) / 8);
        transpose_v0_kernel<<<grid, block>>>(A, B, M, N);
    } else if (version == 1) {
        dim3 block(32, 8);
        dim3 grid((N + 31) / 32, (M + 31) / 32);
        transpose_tiled_kernel<0><<<grid, block>>>(A, B, M, N);
    } else if (version == 2) {
        dim3 block(32, 8);
        dim3 grid((N + 31) / 32, (M + 31) / 32);
        transpose_tiled_kernel<1><<<grid, block>>>(A, B, M, N);
    } else if (version == 3) {
        dim3 block(32, 8);
        dim3 grid((N + 31) / 32, (M + 31) / 32);
        transpose_xor_kernel<<<grid, block>>>(A, B, M, N);
    } else {
        fprintf(stderr, "Unknown version %d\n", version);
        std::exit(EXIT_FAILURE);
    }
}
