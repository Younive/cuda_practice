# Hardware & Micro-Architecture Reference (`sm_86` / RTX 3050 Ti Laptop)

Measured specifications for this device and practical tuning rules for every kernel in this repository.

## 1. Measured Device Specifications

Run `make probe` at any time to re-measure live clocks, empirical memory bandwidth, and cuBLAS baselines.

| Parameter | Value |
| :--- | :--- |
| GPU Model | NVIDIA GeForce RTX 3050 Ti Laptop GPU (Ampere GA107) |
| Compute Capability | `8.6` (`-arch=sm_86`) |
| Streaming Multiprocessors (SMs) | `20` |
| FP32 CUDA Cores | `2560` (`128` per SM, 4 warp schedulers/SM) |
| Global Memory (GDDR6) | `4095.5 MiB` (~4 GiB) |
| Memory Bus & Clock | `128-bit` @ `5501 MHz` (11 Gbps effective) |
| Theoretical Memory Bandwidth | **`176.03 GB/s`** |
| L2 Cache | **`2048 KiB` (2 MiB)** |
| Shared Memory per SM | `100 KiB` (unified L1/SMEM pool of 128 KiB) |
| Shared Memory per Block | `48 KiB` default / **`99 KiB` opt-in** |
| 32-bit Registers per SM / Block | `65,536` / `65,536` |
| Max Threads per Block | `1024` (32 warps) |
| Max Threads per SM | **`1536` (48 warps)** |
| Max Blocks per SM | `16` |
| Warp Size | `32` |
| Base / Max Boost Clock | `1035 MHz` / `2100 MHz` |
| CUDA Toolkit / Driver | `nvcc 11.5` / Driver `13.5` (WSL2) |

---

## 2. Roofline Model

### Compute Ceilings (20 SMs)

| Precision & Pipeline | Ops/clk/SM | @ 1035 MHz (Base) | @ 1700 MHz (Typical Laptop Boost) | @ 2100 MHz (Max Boost) |
| :--- | :---: | :---: | :---: | :---: |
| FP32 CUDA Core (`FFMA`) | 128 FMA = 256 FLOP | 5.30 TFLOP/s | 8.70 TFLOP/s | 10.75 TFLOP/s |
| TF32 Tensor Core (`f32` accum) | 128 FMA = 256 FLOP | 5.30 TFLOP/s | 8.70 TFLOP/s | 10.75 TFLOP/s |
| FP16/BF16 Tensor Core (`f32` accum) | 256 FMA = 512 FLOP | 10.60 TFLOP/s | 17.41 TFLOP/s | 21.50 TFLOP/s |
| FP16 Tensor Core (`f16` accum) | 512 FMA = 1024 FLOP | 21.20 TFLOP/s | 34.82 TFLOP/s | 43.01 TFLOP/s |

> **Ampere Consumer (`sm_86`) vs Datacenter (`sm_80`) Note**: On consumer GA10x GPUs (`sm_86`), FP16 Tensor Core with FP32 accumulate runs at half the rate of FP16 accumulate (and half the per-SM rate of A100), and max threads/SM is `1536` (48 warps) instead of `2048` (64 warps).

### Ridge Point & Classification

$$\text{Arithmetic Intensity (AI)} = \frac{\text{FLOPs}}{\text{Bytes Transferred from GDDR6}}$$

- **FP32 Ridge Point**: $\frac{5.3\text{–}8.7 \text{ TFLOP/s}}{176 \text{ GB/s}} \approx \mathbf{30\text{–}50 \text{ FLOP/byte}}$
- **FP16 Tensor Core (`f32` accum) Ridge Point**: $\approx \mathbf{60\text{–}100 \text{ FLOP/byte}}$

| Regime | Kernels in This Repo | Primary Metric |
| :--- | :--- | :--- |
| **Memory-Bound** ($\text{AI} \ll 30$) | `01` VecAdd, `02` Transpose, `03` Reduce, `04` Softmax, `05` LayerNorm, `06` RMSNorm, `07` SwiGLU/GELU, `10` RoPE, `12` FlashDecoding, `13` Cross-Entropy, `14` W4A16 GEMV | **Effective GB/s** (% of `176.03 GB/s`) |
| **Compute-Bound** ($\text{AI} \gg 30$) | `08` FP32 GEMM, `09` FP16 Tensor Core GEMM, `11` FlashAttention (Prefill) | **TFLOP/s** (% of `cuBLAS` / peak) |

---

## 3. `sm_86` Occupancy & Resource Rules

### Register Budget per Thread (65,536 regs/SM, allocated in 256-reg warp granules)

| Active Warps / SM | Occupancy | Max Regs / Thread |
| :---: | :---: | :---: |
| 48 warps (1536 threads) | 100% | 40 |
| 32 warps (1024 threads) | 66.7% | 64 |
| 24 warps (768 threads) | 50.0% | 80 |
| 16 warps (512 threads) | 33.3% | 128 |
| 8 warps (256 threads) | 16.7% | 255 |

### Shared Memory Opt-In (> 48 KiB per block)

To allocate between 48 KiB and 99 KiB of dynamic shared memory per block on `sm_86`:

```cpp
cudaFuncSetAttribute(
    my_kernel,
    cudaFuncAttributeMaxDynamicSharedMemorySize,
    smem_bytes);
```

### Shared Memory Banks
- `32` banks, `4 bytes` (32 bits) per bank, stride `128 bytes` across all banks.
- Accesses to different addresses in the same bank within a warp serialize (`N`-way bank conflict).
- Fix via **+1 column padding** (simple, slight memory overhead) or **XOR swizzling** (`col ^ row`, zero overhead, required for conflict-free `ldmatrix`).

---

## 4. `sm_86` Key Primitives (CUDA 11.5 Compatible)

### Warp Shuffle Reduction
```cpp
for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffff, val, offset);
}
```

### 128-bit Vectorized Global Memory Access (`LDG.E.128` / `STG.E.128`)
```cpp
float4 v = reinterpret_cast<const float4*>(ptr)[idx];
```
Requires 16-byte alignment (`ptr % 16 == 0`). Always handle non-multiple-of-4 tails safely.

### Ampere Asynchronous Copy (`cp.async`, `sm_80+`)
```cpp
// Copies 16 bytes from global -> shared memory bypassing registers
uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
asm volatile(
    "cp.async.cg.shared.global [%0], [%1], 16;\n"
    :: "r"(smem_addr), "l"(src_gmem));
asm volatile("cp.async.commit_group;\n" ::);
asm volatile("cp.async.wait_group 0;\n" ::); // wait until 0 groups remain in flight
```

### Ampere Tensor Core PTX (`mma.sync.aligned.m16n8k16` & `ldmatrix`)
```cpp
// Load four 8x8 FP16 matrices from SMEM into 4 registers per thread
asm volatile(
    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
    : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_addr));

// D(16x8, f32) = A(16x16, f16) * B(16x8, f16) + C(16x8, f32)
asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
    : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
      "r"(b0), "r"(b1),
      "f"(c0), "f"(c1), "f"(c2), "f"(c3));
```

---

## 5. Profiling & Inspection Commands

- **Check register count, spills (`lmem`), and static SMEM**:
  ```bash
  make ptx P=08_gemm_fp32
  ```
- **Run Nsight Compute** (note: WSL2 requires GPU performance counter access enabled in NVIDIA Control Panel on the Windows host):
  ```bash
  make ncu P=04_softmax ARGS="--version 0 --bench-only --iters 1"
  ```
- **Guard against thermal throttling**: Laptop GPUs boost briefly then settle; use `--iters 30` when comparing close kernel versions and compare median latency.
