# 02 — Out-of-Place Matrix Transpose (`B[j, i] = A[i, j]`)

## Goal
Transpose an `M x N` row-major FP32 matrix into an `N x M` row-major matrix while maintaining fully coalesced global memory reads/writes and zero shared-memory bank conflicts.

## Shapes & Memory Budget
- Edge tests: `32 x 32`, `33 x 65`, `127 x 259`, `1025 x 511`
- Benchmark: `4096 x 4096` FP32 (`64 MiB` read + `64 MiB` write = **`128 MiB`** total traffic >> 2 MiB L2)

## Optimization Ladder (`--version`)
- **v0**: Naive (coalesced read, strided write) — suffers severe uncoalesced writes
- **v1**: `32 x 32` Shared Memory tile (coalesced read + coalesced write, but 32-way bank conflict on SMEM read)
- **v2**: `32 x 33` Padded Shared Memory tile (zero bank conflicts)
- **v3**: `32 x 32` **XOR-Swizzled** Shared Memory tile + 4 rows per thread (`32 x 8` block -> 256 threads) — zero memory overhead, zero bank conflicts, higher ILP

## Commands
```bash
make run P=02_transpose ARGS="--version 0"
make run P=02_transpose ARGS="--all-versions"
```
