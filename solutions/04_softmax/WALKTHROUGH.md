# Walkthrough & Solution Explanation — 04 Row-Wise Safe & Online Softmax

Reference implementation: [`solutions/04_softmax/kernel.cu`](kernel.cu)
Harness & verification: [`problems/04_softmax/main.cu`](../../problems/04_softmax/main.cu)

---

## 1. Problem & `sm_86` Roofline Model

Given a 2D FP32 matrix $X \in \mathbb{R}^{R \times C}$, compute row-wise Softmax:
$$m_r = \max_{0 \le j < C} x_{r, j}, \qquad d_r = \sum_{j=0}^{C-1} \exp(x_{r, j} - m_r), \qquad y_{r, c} = \frac{\exp(x_{r, c} - m_r)}{d_r}$$

### Why Subtracting $m_r$ Is Mandatory
In IEEE-754 FP32, $\exp(x)$ overflows to $+\infty$ for $x > 88.72$. Subtracting $m_r$ guarantees $x_{r, j} - m_r \le 0$, so every exponential lies safely in $(0, 1]$ and the denominator $d_r \ge 1$.

### Two Distinct Transformer Regimes Tested
The harness benchmarks **two shapes** with fundamentally different cache behaviors on the RTX 3050 Ti (`100 KiB` SMEM/SM, `2 MiB` L2):
1. **Attention Score Regime (`R = 4096, C = 1024`, `32 MiB` total)**: Each row is only **`4 KiB`**! Once a thread block reads row $r$ on Pass 1, that `4 KiB` row stays hot in L1/SMEM for Pass 2 and Pass 3.
2. **LM-Head Vocab Regime (`R = 512, C = 32000`, `125 MiB` total)**: Each row is **`125 KiB`**. With `20` SMs running multiple blocks concurrently (`> 20 × 125 KiB = 2.5 MiB > 2 MiB L2`), rows get evicted between passes! Every extra pass over `X` pays full GDDR6 read bandwidth.

 Note: `print_bw_report` always reports **effective algorithmic bandwidth** against the theoretical minimum $2RC \times 4\text{ B}$ (`1` read of $X$ + `1` write of $Y$).
- A **3-pass** uncached kernel actually transfers $4RC$ floats (`3` reads + `1` write) $\to$ capped at **$50\%$** of physical DRAM bandwidth!
- A **2-pass** online kernel transfers $3RC$ floats (`2` reads + `1` write) $\to$ capped at **$66.7\%$** of physical DRAM bandwidth (**$1.33\times$ speedup** over 3-pass!).
- A **1-pass SRAM-cached** kernel transfers $2RC$ floats (`1` read + `1` write) $\to$ reaches **$100\%$** of physical DRAM bandwidth!

---

## 2. Version-by-Version Optimization Ladder

### `v0_safe_3pass` — Classic 3-Pass Safe Softmax
1 block (`256` threads) per row $r$:
- **Pass 1**: Scan `xr[c]` from global memory, reduce `row_max` via `warp_reduce_max` + `smem[32]`.
- **Pass 2**: Scan `xr[c]` a second time, compute `expf(xr[c] - row_max)`, reduce `sum` via `warp_reduce_sum` + `smem[32]`.
- **Pass 3**: Scan `xr[c]` a third time, write `yr[c] = expf(xr[c] - row_max) * inv_sum`.
- **Cost**: `3` global memory reads of `X`, `1` global memory write of `Y`, and `4` `__syncthreads()` barriers.

### `v1_online_2pass` — Milakov & Gimelshein Online Softmax
How can we compute $d_r = \sum_j e^{x_j - m_r}$ **before** knowing the true global maximum $m_r$?
Maintain a running pair $(m, d)$ where $d = \sum_{j \in S} e^{x_j - m}$ is always normalized relative to the **current** max $m$. When combining two partial states $A = (m_a, d_a)$ and $B = (m_b, d_b)$:
$$m_{\text{new}} = \max(m_a, m_b), \qquad d_{\text{new}} = d_a \, e^{m_a - m_{\text{new}}} + d_b \, e^{m_b - m_{\text{new}}}$$

```cpp
struct MD { float m; float d; };

__device__ __forceinline__ MD md_combine(MD a, MD b) {
    if (a.d == 0.0f) return b;
    if (b.d == 0.0f) return a;
    float m_new = fmaxf(a.m, b.m);
    float d_new = a.d * expf(a.m - m_new) + b.d * expf(b.m - m_new);
    return {m_new, d_new};
}
```
- **Crucial edge-case guard**: Identity state is `{-FLT_MAX, 0.0f}`. Without `if (a.d == 0.0f) return b;`, combining two empty lanes (e.g., when $C = 1$ or $C = 7 < 256$!) computes `expf(-FLT_MAX - (-FLT_MAX)) = expf(NaN) = NaN`, poisoning the entire row!
- **Associativity enables parallel warp & block reduction**:
  - Single element $x$ is just the state `MD{x, 1.0f}` (since $e^{x - x} = 1$).
  - `warp_reduce_md` shuffles both `.m` and `.d` across lanes via `__shfl_down_sync` and combines with `md_combine`.
  - Block reduction combines the 8 warp `MD` structs in `__shared__ MD smem[32]`.
- **Result**: Pass 1 and Pass 2 fuse into **one global read of `X`** (`2` barriers instead of `4`, `3RC` total DRAM traffic instead of `4RC`).
- **Connection to FlashAttention**: This exact $(m, d)$ rescaling operator is the mathematical engine of **Lab 11 (`11_flash_attention`)**, **Lab 12 (`12_flash_decoding_kv_cache`)**, and **Lab 13 (`13_fused_cross_entropy`)**!

### `v2_vec_online_cached` — Hybrid Regime Dispatch (`SMEM Cache` + `float4` Online)
`launch_softmax` inspects $C$ at launch time and dispatches to the optimal micro-kernel for each regime:
1. **Small/Medium Row Fast Path (`C <= 4096` $\le 16\text{ KiB}$ SMEM)**: `softmax_v2_cached_kernel`
   - Allocates `extern __shared__ float row_cache[]` (`C * 4` bytes; e.g., `4 KiB` at `C = 1024`).
   - Pass 1 loads `v = xr[c]` from GDDR6 **once**, stores `row_cache[c] = v` into SRAM, and updates `local = md_combine(local, MD{v, 1.0f})`.
   - Pass 2 reads `row_cache[c]` from **on-chip SRAM** instead of GDDR6 and writes `yr[c]`, achieving true **`1R + 1W` (`2RC`)** global traffic!
2. **Large Vocab Fast Path (`C > 4096`, e.g., `C = 32000` = `125 KiB`)**: `softmax_v2_vec_online_kernel`
   - `125 KiB` exceeds `sm_86`'s `99 KiB` max dynamic SMEM/block, so caching the full row in SMEM is impossible.
   - Checks 16-byte row alignment (`(uintptr_t(xr) & 15) == 0` — note `32000 * 4 = 128,000` is divisible by 16, whereas odd $C = 513$ safely falls back to scalar for unaligned rows!).
   - Loads `float4 v = xr4[i]` (`LDG.E.128`) and pre-reduces the 4 lanes locally:
     ```cpp
     float m4 = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
     float d4 = expf(v.x - m4) + expf(v.y - m4) + expf(v.z - m4) + expf(v.w - m4);
     local = md_combine(local, MD{m4, d4});
     ```
     Notice this calls `md_combine` **once per 4 elements** instead of 4 times (saving 3 extra `fmaxf` + rescale `expf`s per `float4`!), then writes normalized outputs via `STG.E.128`.

---

## 3. `sm_86` Micro-Architecture, Occupancy & SASS Analysis

| Kernel | Regs / Thread | Static + Dyn SMEM | Block Size | Active Blocks / SM | `sm_86` Occupancy | Key SASS Instructions |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `softmax_v0_kernel` | 18 | 128 B | 256 (8w) | 6 | **100%** (48w) | `BAR.SYNC:4`, `LDG.E.CONSTANT:3`, `SHFL.DOWN:21` |
| `softmax_v1_online_kernel` | 18 | 256 B | 256 (8w) | 6 | **100%** (48w) | `BAR.SYNC:2`, `LDG.E.CONSTANT:2`, `LDS.64:2`, `STS.64:2` |
| `softmax_v2_cached_kernel` (`C=1024`) | 19 | 256 B + 4 KiB | 256 (8w) | 6 (`25.5 KiB` < 100 KiB) | **100%** (48w) | `LDG.E.CONSTANT:1`, `STS:1`, `LDS:1`, `STG.E:1` |
| `softmax_v2_vec_online_kernel` (`C=32000`) | 29 | 256 B | 256 (8w) | 6 | **100%** (48w) | `LDG.E.128.CONSTANT:2`, `STG.E.128:1`, `MUFU.EX2:33` |

- Notice `LDS.64` / `STS.64` in `v1` and `v2`: `nvcc` packs the 8-byte `struct MD { float m; float d; }` into a single **64-bit shared memory load/store**!

---

## 4. Live RTX 3050 Ti Benchmark Results

| Version | Edge Shapes (`16×1` .. `16×8192`) | `Attn 4096×1024` (`32 MiB`) | `Vocab 512×32000` (`125 MiB`) | Vocab Speedup vs `v0` |
| :--- | :---: | :---: | :---: | :---: |
| `v0_safe_3pass` | PASS (`max_abs <= 6e-8`) | `1.648 ms` (`20.37 GB/s`) | `12.446 ms` (`10.53 GB/s`) | `1.00×` |
| `v1_online_2pass` | PASS (`max_abs <= 1.2e-7`) | `1.656 ms` (`20.26 GB/s`) | `9.450 ms` (`13.87 GB/s`) | **`1.32×`** |
| `v2_vec_online_cached` | PASS (`max_abs <= 1.2e-7`) | **`1.646 ms` (`20.39 GB/s`)** | **`9.510 ms` (`13.78 GB/s`)** | **`1.31×`** |

### Roofline Verification of the Numbers!
Look at the `Vocab 512×32000` effective bandwidths vs our live `20.54 GB/s` GDDR6 D2D ceiling:
- **`v0` (3 reads + 1 write = `4×` bytes vs `2×` algorithmic metric)**:
  Theoretical cap = $\frac{2}{4} \times 20.8 \text{ GB/s} = \mathbf{10.4 \text{ GB/s}}$ $\to$ Measured: **`10.53 GB/s`**!
- **`v1` / `v2` (2 reads + 1 write = `3×` bytes vs `2×` algorithmic metric)**:
  Theoretical cap = $\frac{2}{3} \times 20.8 \text{ GB/s} = \mathbf{13.87 \text{ GB/s}}$ $\to$ Measured: **`13.87 GB/s`** ($\mathbf{1.317\times}$ speedup vs theoretical $4/3 = \mathbf{1.333\times}$)!
- **`Attn 4096×1024` (`1` read + `1` write = `2×` bytes)**:
  Theoretical cap = $\frac{2}{2} \times 20.54 \text{ GB/s} = \mathbf{20.54 \text{ GB/s}}$ $\to$ Measured: **`20.39 GB/s`** (**99.3%** of empirical D2D ceiling)!

---

## 5. Key Takeaways & Commands

1. **Know whether a row fits in SRAM (`C <= 4096`) or spills to GDDR6 (`C = 32000`)**: cache-resident rows achieve `1R + 1W`; vocab-sized rows require Online Softmax (`2R + 1W`).
2. **Online Softmax `(m, d)` is associative**, letting warps reduce `(max, sum_exp)` simultaneously with `SHFL.DOWN` and 64-bit `LDS.64`/`STS.64`.
3. **Always guard empty partial states (`d == 0.0f`)** so `-FLT_MAX - (-FLT_MAX)` never produces `NaN`.

```bash
make run P=04_softmax SOL=1 ARGS="--all-versions"
make ptx P=04_softmax SOL=1
```
