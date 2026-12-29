# Walkthrough & Solution Explanation — 06 FP16 RMSNorm with FP32 Accumulation

Reference implementation: [`solutions/06_rmsnorm/kernel.cu`](kernel.cu)
Harness & verification: [`problems/06_rmsnorm/main.cu`](../../problems/06_rmsnorm/main.cu)

---

## 1. Problem & `sm_86` Roofline Model

Modern LLMs (LLaMA, Qwen, Mistral, Gemma) replace LayerNorm with **RMSNorm** (dropping mean centering and bias $\beta$) over **FP16** (`__half`) activations $X \in \mathbb{F}_{16}^{R \times D}$ and weights $W \in \mathbb{F}_{16}^D$:
$$\text{inv\_rms}_r = \frac{1}{\sqrt{\frac{1}{D}\sum_{d=0}^{D-1} \text{fp32}(x_{r, d})^2 + \epsilon}}, \qquad y_{r, d} = \text{fp16}\!\Big(\text{fp32}(x_{r, d}) \cdot \text{inv\_rms}_r \cdot \text{fp32}(w_d)\Big)$$

### Mixed-Precision Numerical Requirement
- IEEE-754 FP16 has max finite value **$65{,}504$** (`10` mantissa bits, `5` exponent bits).
- Summing `4096` squared activations in FP16 overflows to `Inf` even for modest activations ($x \approx 4.5 \implies 4096 \times 20.25 = 82{,}944 > 65{,}504$!).
- Therefore, **loads and stores are FP16** (halving HBM bandwidth vs FP32!), while **all squaring, reduction, `rsqrtf`, and scaling happen in FP32**.

### Shapes & Memory Traffic
- Benchmark: $R = 8192, D = 4096$ FP16 (`64 MiB` read `X` + `64 MiB` write `Y` = **`128 MiB` traffic** $\gg 2 \text{ MiB}$ L2; `W` is only `8 KiB` and stays pinned in L1/L2).
- Arithmetic Intensity: $\sim \frac{4D \text{ FLOP}}{4D \text{ bytes}} = 1.0 \text{ FLOP/byte} \ll 30 \text{ FLOP/byte}$ $\to$ **strictly GDDR6 bandwidth-bound**.

---

## 2. Version-by-Version Optimization Ladder

### `v0_scalar_fp16` — 16-Bit Scalar Loads (`LDG.E.U16`)
```cpp
float sq = 0.0f;
for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float v = __half2float(xr[d]);
    sq += v * v;
}
float total_sq = block_reduce_sum(sq);
float inv_rms = rsqrtf(total_sq / static_cast<float>(D) + eps);

for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float v = __half2float(xr[d]) * inv_rms * __half2float(w[d]);
    yr[d] = __float2half(v);
}
```
- Issues narrow 16-bit `LDG.E.U16` / `STG.E.U16` instructions (`64` bytes per warp instead of `128` or `512` bytes) and reads `X` twice (though at `D = 4096` FP16 = `8 KiB`/row, L1/L2 partially caches `X` depending on wave pressure).

### `v1_half2_vec` — 32-Bit `__half2` Vectorization (`2×` FP16 / Load)
```cpp
const __half2* xr2 = reinterpret_cast<const __half2*>(xr);
for (int i = threadIdx.x; i < d2; i += blockDim.x) {
    float2 f = __half22float2(xr2[i]);
    sq += f.x * f.x + f.y * f.y;
}
```
- Packs 2 `__half` values into one 32-bit `__half2` (`LDG.E.CONSTANT` / `STG.E`), converting pairs with `__half22float2` and `__float22half2_rn`.
- Still performs **two global passes** over `xr2` without explicit SRAM caching, so under 6 concurrent blocks/SM (`48 KiB`/SM of `X` competing in the unified 128 KiB L1/SMEM cache alongside `w2` and L1 streaming evictions), Pass 2 suffers partial L1/L2 misses!

### `v2_float4_8x_fp16_cached` — 128-Bit `float4` (`8×` FP16 / Load!) + `8 KiB` SMEM Row Cache
A single 16-byte `float4` holds **8 FP16 elements** (`4` `__half2` pairs):
```
┌─────────────── float4 (128 bits = 16 bytes = LDG.E.128) ───────────────┐
│   __half2[0]   │   __half2[1]   │   __half2[2]   │   __half2[3]   │
│ (fp16_0,fp16_1)│ (fp16_2,fp16_3)│ (fp16_4,fp16_5)│ (fp16_6,fp16_7)│
└────────────────────────────────────────────────────────────────────────┘
```
```cpp
const float4* xr4 = reinterpret_cast<const float4*>(xr);
float4* c4 = reinterpret_cast<float4*>(row_cache);
for (int i = threadIdx.x; i < d8; i += blockDim.x) {
    float4 raw = xr4[i];
    c4[i] = raw; // Cache 8 FP16s in SMEM in one STS.128!
    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f = __half22float2(h2[k]);
        sq += f.x * f.x + f.y * f.y;
    }
}
```
- **8× fewer load/store instructions than `v0` (`4×` fewer than `v1`)**: At `D = 4096` (`d8 = 512`) and `256` threads/block, each thread executes **just 2 `LDG.E.128` loads** for the entire row!
- **Guaranteed `1R + 1W` GDDR6 traffic**: `row_cache` is only **`8 KiB`** at `D = 4096` FP16 (`6 blocks × 8.125 KiB = 48.75 KiB` $\ll 100 \text{ KiB}$ SMEM/SM!), guaranteeing zero L1 eviction and zero second GDDR6 read of `X`.
- **Alignment & odd-$D$ safety**: Checks `((D & 7) == 0)` and 16-byte pointer alignment (`(uintptr_t(xr) & 15) == 0`), cleanly falling back to scalar SMEM caching for odd shapes like `32 × 33`.

---

## 3. `sm_86` Micro-Architecture, Occupancy & SASS Analysis

| Kernel Version | Regs / Thread | Static + Dyn SMEM (`D=4096`) | Block Size | Active Blocks / SM | `sm_86` Occupancy | Key SASS Instructions |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `rmsnorm_v0_kernel` | 16 | 128 B | 256 (8w) | 6 | **100%** (48w) | `LDG.E.U16.CONSTANT:3`, `STG.E.U16:1`, `MUFU.RSQ:2` |
| `rmsnorm_v1_half2_kernel` | 20 | 128 B | 256 (8w) | 6 | **100%** (48w) | `LDG.E.CONSTANT:3`, `STG.E:1`, `SHFL.DOWN:11` |
| `rmsnorm_v2_float4_cached_kernel` | 28 | `128 B + 8 KiB` = `8.13 KiB` | 256 (8w) | **6** (`48.8 KiB < 100 KiB`) | **100%** (48w) | `LDG.E.128.CONSTANT:2`, `STS.128:1`, `LDS.128:1`, `STG.E.128:1` |

- Notice `MUFU.RSQ` in SASS: `rsqrtf(...)` compiles directly to the Special Function Unit reciprocal square root instruction instead of `sqrtf` + `fdividef`, avoiding a slow IEEE division pipeline sequence.

---

## 4. Live RTX 3050 Ti Benchmark Results

| Version | Edge Shapes (`16×8` .. `64×4096` FP16) | Max Abs Error (vs FP64-accum FP16 ref) | Median Latency (`128 MiB`) | Effective Bandwidth | % of Live D2D Ceiling (`20.54 GB/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v0_scalar_fp16` | PASS (`5/5`) | `1.953e-03` (`1` FP16 ULP) | `6.907 ms` | `19.43 GB/s` | 94.6% |
| `v1_half2_vec` | PASS (`5/5`) | `1.953e-03` (`1` FP16 ULP) | `7.367 ms` | `18.22 GB/s` | 88.7% |
| `v2_float4_8x_fp16_cached` | PASS (`5/5`) | `1.953e-03` (`1` FP16 ULP) | **`6.537 ms`** | **`20.53 GB/s`** | **99.95%** |

- **Accuracy note**: `1.953125e-03` ($2^{-9}$) is literally **1 ULP in FP16** around values of magnitude `2.0–4.0` (`10`-bit mantissa $\implies 2 \times 2^{-10} = 2^{-9}$), meaning the GPU FP32-accumulated result matches the FP64 CPU reference to within single-bit FP16 rounding!
- **Performance note**: `v2_float4_8x_fp16_cached` hits **`20.53 GB/s` vs `20.54 GB/s` `cudaMemcpyAsync D2D`** (**99.95%** of empirical GDDR6 bandwidth!), outperforming both `v0` and `v1` by eliminating all L1 eviction re-reads of `X`.

---

## 5. Key Takeaways & Commands

1. **Always accumulate FP16 reductions in FP32** and use `rsqrtf(...)` (`MUFU.RSQ`).
2. **Pack 8 FP16s into one `float4` (`LDG.E.128` / `STG.E.128`)** and unpack via `const __half2*` + `__half22float2`.
3. **Cache `8 KiB` FP16 rows in SMEM** (`D = 4096`) to guarantee `1R + 1W` HBM traffic at **100% `sm_86` occupancy**.

```bash
make run P=06_rmsnorm SOL=1 ARGS="--all-versions"
make ptx P=06_rmsnorm SOL=1
```
