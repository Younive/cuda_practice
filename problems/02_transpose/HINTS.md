# Hints — 02 Matrix Transpose

## Level 1 — Why Naive Transpose Is Slow
- In v0, `B[col * M + row] = A[row * N + col]` reads contiguous addresses across `threadIdx.x`, but writes with stride `M` floats (16 KiB at `M=4096`). Each warp hits 32 different 128-byte cache lines -> massive write amplification.
- Staging a `TILE x TILE` block in shared memory lets the warp read rows of `A` coalesced into SMEM, `__syncthreads()`, then read columns of SMEM and write rows of `B` coalesced.

## Level 2 — Bank Conflicts & Padding vs XOR Swizzling
- `sm_86` shared memory has 32 banks of 4 bytes each. In a `float tile[32][32]`, element `tile[r][c]` maps to bank `(r * 32 + c) % 32 = c`.
- Reading a column `tile[threadIdx.x][col]` forces all 32 threads in a warp to access the same bank `col` -> **32-way bank conflict**!
- **v2 (+1 Padding)**: Declare `__shared__ float tile[32][33]`. Now `tile[r][c]` maps to bank `(r * 33 + c) % 32 = (r + c) % 32`. Column reads hit 32 distinct banks!
- **v3 (XOR Swizzle)**: Keep `__shared__ float tile[32][32]` (no wasted padding), and index column as `c ^ r`: store `tile[r][c ^ r]`, load `tile[c][r ^ c]`. Since `x -> x ^ k` is a bijection on `0..31`, both row writes and column reads are 100% bank-conflict-free!

## Level 3 — Block Geometry & Bounds Checking
- Launching a `32 x 8` block (256 threads) where each thread loops `for (int k = 0; k < 32; k += 8)` handles a `32 x 32` tile with fewer threads (good occupancy on `sm_86`'s 48 warps/SM) and more independent instructions per thread.
- Remember to compute output coordinates separately from input coordinates:
  - Input tile origin: `(bx * 32, by * 32)` -> read `A[(by*32 + ty) * N + (bx*32 + tx)]`
  - Output tile origin in `B (N x M)`: `(by * 32, bx * 32)` -> write `B[(bx*32 + ty) * M + (by*32 + tx)]`
  - Guard BOTH global read (`row < M && col < N`) and global write (`out_row < N && out_col < M`) independently for non-square matrices!
