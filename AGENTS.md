# Agent Memory — `cuda_practice`

Project-specific hardware profile, toolchain constraints, repository layout, and tutoring conventions for AI agents working in this workspace.

## Device Hardware Profile (Measured)

- **GPU**: NVIDIA GeForce RTX 3050 Ti Laptop GPU (Ampere GA107, `sm_86`, Compute Capability 8.6)
- **Environment**: WSL2 on Ubuntu 22.04 (`/usr/lib/wsl/lib/libcuda.so.1`)
- **SMs**: 20 SMs (2560 FP32 CUDA cores total; 128 FP32 FMA/clk/SM)
- **Occupancy Limits (`sm_86`)**:
  - Max threads/SM: **1536 (48 warps/SM)** — note this is lower than A100 (`sm_80`)'s 2048 threads/SM
  - Max blocks/SM: 16
  - Max threads/block: 1024
  - Registers/SM & Registers/block: 65,536 (32-bit)
  - Shared Memory/SM: **100 KiB** (48 KiB default/block, **99 KiB opt-in/block** via `cudaFuncSetAttribute`)
- **Memory Subsystem**:
  - VRAM: **4095.5 MiB (~4 GiB GDDR6)** — keep all test allocations well under 1.5 GiB to prevent OOM
  - Bus: 128-bit @ 5501 MHz -> **176.03 GB/s theoretical peak**
  - L2 Cache: **2048 KiB (2 MiB)** — benchmarks must flush L2 (e.g., 16 MiB memset) and use > 2 MiB working sets to measure true GDDR6 bandwidth
- **Clocks & Compute**:
  - Base/query clock: 1035 MHz, Max boost: 2100 MHz (laptop thermal throttling applies)
  - FP32: ~5.3–10.75 TFLOP/s
  - 3rd-gen Tensor Cores (`sm_86`): FP16/BF16 with FP32 accum = 256 FMA/clk/SM (2x FP32 rate); FP16 with FP16 accum = 512 FMA/clk/SM (4x FP32 rate)
  - Supported Ampere ISA features: `mma.sync.aligned.m16n8k16`, `ldmatrix.sync.aligned`, `cp.async.cg.shared.global`, `nvcuda::wmma`, `__nv_bfloat16`

## Toolchain Constraints

- **Compiler**: `nvcc 11.5` (`/usr/bin/nvcc`, driver 13.5), `g++ 11.4.0`, `GNU Make 4.3`
- **Available Libraries**: `libcudart`, `libcublas`, `libcublasLt`, `cub`, `thrust`, `cuda_fp16.h`, `cuda_bf16.h`, `mma.h`, `cuda_pipeline.h`
- **Unavailable**: No `cmake`, no `ninja`, no `nsys`, no `torch` in system Python, no `cutlass`
- **Profiler**: `/usr/local/NVIDIA-Nsight-Compute-2026.4/ncu`
- **Hard Compatibility Rules**:
  - Always compile with `-arch=sm_86 -std=c++14` (`nvcc 11.5` + `g++ 11.4` fails under `-std=c++17` when libstdc++ 11 pulls in `bits/std_function.h`). Do not use Hopper `sm_90` TMA/WGMMA or `cuda_fp8.h`.
  - Always run binaries with `LD_LIBRARY_PATH=/usr/lib/wsl/lib` (handled automatically by `Makefile`'s `RUN_ENV`). Ubuntu's `/lib/x86_64-linux-gnu/libcuda.so.1` otherwise shadows WSL2's `/usr/lib/wsl/lib/libcuda.so.1` when `-lcublas` is linked.
  - Laptop power state affects live clocks (battery/P8 mode can cap bandwidth ~20 GB/s and FP32 ~1.7 TFLOP/s; AC performance mode reaches full clocks). Always run `make probe` before benchmarking to know the current live ceiling.
  - Keep the build 100% standalone using GNU Make + CUDA + cuBLAS

## Repository Structure

- `HARDWARE.md` — Detailed `sm_86` specs, occupancy tables, roofline guide, and PTX cheat sheet
- `Makefile` — Unified build, run, PTX/SASS inspection, NCU profiling, and solution test targets
- `common/cuda_utils.cuh` — Error checks, `GpuTimer`, `L2Flusher`, RNG, FP16/BF16 conversions, verification & roofline reporting
- `tools/device_probe.cu` — Measures live GPU specs, empirical D2D bandwidth, and cuBLAS FP32/FP16 TFLOP/s
- `problems/<NN_name>/` — Practice workspace for the user (`README.md`, `HINTS.md`, starter `kernel.cu`, harness `main.cu`)
- `solutions/<NN_name>/kernel.cu` — Separate reference solutions (compiled against `problems/<NN_name>/main.cu` via `SOL=1`)

## Build & Verification Commands

- Hardware probe: `make probe`
- Build & run starter: `make run P=01_elementwise_vec_add ARGS="--version 0"`
- Build & run reference solution: `make run P=01_elementwise_vec_add SOL=1 ARGS="--version 0"`
- Inspect registers/SMEM/SASS: `make ptx P=08_gemm_fp32`
- Build all starters: `make build-all`
- Test all reference solutions: `make test-solutions`

## Tutoring & Assistance Guidelines

1. **Do not spoil `solutions/`** unless the user explicitly asks to see a solution or compare against one.
2. When the user is stuck on a problem in `problems/<NN_name>/`, guide them progressively using `HINTS.md` (Level 1 -> Level 2 -> Level 3) before showing concrete code.
3. Always ground performance advice in this GPU's roofline:
   - Memory-bound kernels (`01`–`07`, `10`, `12`, `13`, `14`): evaluate by achieved GB/s vs 176.03 GB/s (and empirical `device_probe` D2D ceiling).
   - Compute-bound kernels (`08`, `09`, `11`): evaluate by achieved TFLOP/s vs cuBLAS / theoretical peak.
4. Watch `sm_86` occupancy traps: 48 warps/SM (not 64) and 100 KiB SMEM/SM (48 KiB default/block without `cudaFuncSetAttribute`).
