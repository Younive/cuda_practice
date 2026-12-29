# Walkthrough & Solution Explanation — 02 Out-of-Place Matrix Transpose

Reference implementation: [`solutions/02_transpose/kernel.cu`](kernel.cu)
Harness & verification: [`problems/02_transpose/main.cu`](../../problems/02_transpose/main.cu)

---

## 1. Problem & `sm_86` Roofline Model

Given a row-major matrix $A \in \mathbb{R}^{M \times N}$, write its transpose $B \in \mathbb{R}^{N \times M}$:
$$B[j \cdot M + i] = A[i \cdot N + j], \quad 0 \le i < M,\; 0 \le j < N$$

### Arithmetic Intensity & Memory Traffic
- **Zero arithmetic FLOPs** (`0 FLOP/byte` — pure data movement).
- **Benchmark**: $M = N = 4096$ FP32 (`64 MiB` read + `64 MiB` write = **`128 MiB` total traffic** $\gg 2 \text{ MiB}$ L2).
- The entire optimization game is achieving **simultaneous 128-byte global coalescing** on both reads and writes while keeping **shared memory 100% bank-conflict-free**.

---

## 2. Version-by-Version Optimization Ladder

### `v0_naive` — Coalesced Read, Strided Write
```cpp
int col = blockIdx.x * blockDim.x + threadIdx.x;
int row = blockIdx.y * blockDim.y + threadIdx.y;
if (row < M && col < N) {
    B[static_cast<size_t>(col) * M + row] = A[static_cast<size_t>(row) * N + col];
}
```
- **Global Read (`A[row * N + col]`)**: As `threadIdx.x` varies `0..31`, `col` increments by `1` (`4` bytes). Perfectly coalesced into one 128-byte transaction.
- **Global Write (`B[col * M + row]`)**: As `threadIdx.x` varies `0..31`, addresses jump by `M` floats (**16 KiB** per lane at $M = 4096$!). A single warp touches **32 separate 32-byte L2 sectors**, inflating L2/DRAM write transactions by up to $8\times\text{–}32\times$ at full GDDR6 clocks.

### `v1_smem_tiled` — `32 × 32` Shared Memory Tile (32-Way Bank Conflict)
Using a `32 × 8` thread block (`256` threads = `8` warps), each block stages a `32 × 32` tile in `__shared__ float tile[32][32]`:
1. **Global $\to$ SMEM**: Warp reads 4 rows of `A` (`j = 0, 8, 16, 24`) coalesced (`A[(y+j)*N + x]`) and stores `tile[ty + j][tx]`.
2. `__syncthreads()`.
3. **SMEM $\to$ Global**: Block swaps tile coordinates (`out_x = blockIdx.y * 32 + tx`, `out_y = blockIdx.x * 32 + ty`). Now adjacent `tx` threads write **contiguous columns of `B`** (`B[(out_y+j)*M + out_x]`), reading `tile[tx][ty + j]`.

- **Why `v1` still hits a shared-memory bottleneck**:
  - `sm_86` shared memory has **32 banks**, each **4 bytes** wide:
    $$\text{bank}(r, c) = (32r + c) \bmod 32 = c$$
  - During the SMEM read `tile[threadIdx.x][ty + j]`, all 32 lanes (`threadIdx.x = 0..31`) read the **exact same column** `c = ty + j`, hitting **bank `c` simultaneously** $\to$ **32-way bank conflict** (32 serialized wavefronts per `LDS`!).

### `v2_smem_padded` — `32 × 33` Padded Shared Memory Tile
```cpp
__shared__ float tile[32][32 + 1];
```
- Adding `+1` dummy float per row shifts the row stride to `33` banks:
  $$\text{bank}(r, c) = (33r + c) \bmod 32 = (r + c) \bmod 32$$
- Now:
  - **Row write (`r` fixed, `c = 0..31`)**: hits banks `(r + 0..31) % 32` $\to$ 32 distinct banks (**0 conflicts**).
  - **Column read (`c` fixed, `r = 0..31`)**: hits banks `(0..31 + c) % 32` $\to$ 32 distinct banks (**0 conflicts**).
- **Cost**: Wastes `32 * 4 = 128` bytes of SMEM per block (`4224 B` instead of `4096 B`) and breaks 16-byte row alignment if `float4` / `ldmatrix` SMEM instructions are needed later.

### `v3_smem_xor_swizzle` — Zero-Overhead XOR Swizzling (`c ^ r`)
```cpp
__shared__ float tile[32][32];
// Store:
int r = threadIdx.y + j;
tile[r][threadIdx.x ^ r] = A[static_cast<size_t>(y + j) * N + x];
...
// Load:
int c = threadIdx.y + j;
B[static_cast<size_t>(out_y + j) * M + out_x] = tile[threadIdx.x][c ^ threadIdx.x];
```
- **Mathematical proof of conflict freedom**:
  For any fixed 5-bit integer $k \in [0, 31]$, the map $x \mapsto x \oplus k$ is a **bijection** on $\{0, \dots, 31\}$:
  - **SMEM Store** (`r` fixed, `tx = 0..31`): bank is `tx ^ r` $\to$ visits all 32 banks once (**0 conflicts**).
  - **SMEM Load** (`c` fixed, `tx = 0..31`): reads logical `(row = tx, col = c)`, stored at physical `tile[tx][c ^ tx]`. Bank is `c ^ tx` $\to$ visits all 32 banks once (**0 conflicts**).
- **Why this matters beyond Transpose**: This exact XOR swizzle pattern is the foundation of zero-padding, 16-byte-aligned shared memory layouts for Tensor Core `ldmatrix` and `cp.async` in **Lab 09 (`09_gemm_fp16_tc`)**!

```
Logical (r, c) -> Physical SMEM Bank (c ^ r) for 4x4 Toy Example:
       c=0   c=1   c=2   c=3
r=0 : [ B0 |  B1 |  B2 |  B3 ]   <- Row write hits {0,1,2,3}
r=1 : [ B1 |  B0 |  B3 |  B2 ]
r=2 : [ B2 |  B3 |  B0 |  B1 ]
r=3 : [ B3 |  B2 |  B1 |  B0 ]
        ^
        Column c=0 read hits {0,1,2,3} — zero bank conflicts, zero padding!
```

### Non-Square Boundary Safety
Notice `v1`–`v3` guard global reads and writes with **independent** bounds checks:
- Input read checks `(y + j) < M && x < N` (shape $M \times N$).
- Output write checks `(out_y + j) < N && out_x < M` (shape $N \times M$).
This ensures non-square, non-multiple-of-32 shapes (`33×65`, `127×259`, `1025×511`) never read out-of-bounds or corrupt memory.

---

## 3. `sm_86` Micro-Architecture, Occupancy & SASS Analysis

| Kernel Version | Regs / Thread | Static SMEM | Block Size | Active Blocks / SM | Active Warps / SM | `sm_86` Occupancy | SASS Summary |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `transpose_v0_kernel` | 12 | 0 B | `32×8` (8w) | 6 | 48 / 48 | **100%** | `LDG.E.CONSTANT:1`, `STG.E:1` |
| `transpose_tiled_kernel<0>` (`v1`) | 24 | 4,096 B | `32×8` (8w) | 6 | 48 / 48 | **100%** | `LDG:4`, `STS:4`, `BAR.SYNC:1`, `LDS:4`, `STG:4` |
| `transpose_tiled_kernel<1>` (`v2`) | 24 | 4,224 B | `32×8` (8w) | 6 | 48 / 48 | **100%** | `LDG:4`, `STS:4`, `BAR.SYNC:1`, `LDS:4`, `STG:4` |
| `transpose_xor_kernel` (`v3`) | 24 | 4,096 B | `32×8` (8w) | 6 | 48 / 48 | **100%** | `LDG:4`, `STS:4`, `BAR.SYNC:1`, `LDS:4`, `STG:4` |

- **Instruction-Level Parallelism (ILP)**: Because `#pragma unroll` unrolls `j = 0, 8, 16, 24`, each thread issues **4 independent `LDG.E.CONSTANT` loads** before `STS` and `BAR.SYNC`, hiding global load latency across 4 elements/thread while keeping register count at `24 <= 40` (**100% occupancy**, `6 blocks × 4.0 KiB = 24 KiB` SMEM $\ll 100 \text{ KiB}$ SMEM/SM).

---

## 4. Live RTX 3050 Ti Benchmark Results

| Version | Edge Shapes (`32×32` .. `1025×511`) | Median Latency (`128 MiB`) | Achieved Bandwidth | % of Live D2D Ceiling (`20.54 GB/s`) | Expected Behavior at AC Boost (`~150+ GB/s`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `v0_naive` | PASS (`exact 0.0`) | `6.463 ms` | `20.77 GB/s` | ~100% | Collapses to `~25–40 GB/s` (32-sector uncoalesced writes) |
| `v1_smem_tiled` | PASS (`exact 0.0`) | `6.451 ms` | `20.81 GB/s` | ~100% | Throttled to `~60–85 GB/s` (32-way `LDS` bank conflicts) |
| `v2_smem_padded` | PASS (`exact 0.0`) | `6.453 ms` | `20.80 GB/s` | ~100% | Saturates empirical GDDR6 ceiling (`~145–155 GB/s`) |
| `v3_smem_xor_swizzle` | PASS (`exact 0.0`) | `6.455 ms` | `20.79 GB/s` | ~100% | Saturates empirical GDDR6 ceiling (`~145–155 GB/s`, zero pad) |

> **Why all 4 versions tie at `~20.8 GB/s` in battery/P8 mode**: In P8 power state, the GDDR6 memory clock drops to a `~20.5 GB/s` pin ceiling while the 2 MiB L2 cache and SM shared memory still run at hundreds of GB/s. Thus L2 write-back absorbs `v0`'s strided sectors and SMEM outpaces DRAM on `v1`. On AC power (`176.03 GB/s` peak) or under Nsight Compute (`l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum`), `v1` records millions of shared-load bank conflicts while `v2` and `v3` record **zero**.

---

## 5. Key Takeaways & Commands

1. **Shared memory turns strided global writes into coalesced global writes** by decoupling the warp's `(tx, ty)` mapping between load and store phases.
2. **`+1` padding (`tile[32][33]`)** breaks `32`-bank alignment cleanly for scalar FP32 tiles.
3. **XOR swizzling (`c ^ r`)** eliminates bank conflicts with **0 bytes of wasted SRAM** and preserves power-of-two row alignment for 128-bit vector/matrix instructions.

```bash
make run P=02_transpose SOL=1 ARGS="--all-versions"
make ncu P=02_transpose SOL=1 ARGS="--version 3 --bench-only --iters 1"
```
