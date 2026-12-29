# Walkthrough & Solution Explanation — 05 Row-Wise LayerNorm (2-Pass vs Parallel Welford)

Reference implementation: [`solutions/05_layernorm/kernel.cu`](kernel.cu)
Harness & verification: [`problems/05_layernorm/main.cu`](../../problems/05_layernorm/main.cu)

---

## 1. Problem & `sm_86` Roofline Model

Given activations $X \in \mathbb{R}^{R \times D}$ and learnable affine vectors $\gamma, \beta \in \mathbb{R}^D$, compute for each row $0 \le r < R$:
$$\mu_r = \frac{1}{D}\sum_{d=0}^{D-1} x_{r, d}, \qquad \sigma_r^2 = \frac{1}{D}\sum_{d=0}^{D-1} (x_{r, d} - \mu_r)^2$$
$$y_{r, d} = \frac{x_{r, d} - \mu_r}{\sqrt{\sigma_r^2 + \epsilon}} \cdot \gamma_d + \beta_d$$

### Memory Traffic & L2 Residency Analysis
At the benchmark shape $R = 4096, D = 4096$ FP32:
- `X` is `64 MiB` and `Y` is `64 MiB` $\to$ minimum algorithmic HBM traffic is **`128 MiB`** (`1` read of `X` + `1` write of `Y`).
- `gamma` and `beta` are only **`16 KiB` each** (`32 KiB` total) and are reused identically across all `4096` blocks $\to$ they stay **100% resident in the 2 MiB L2 cache** (and L1) after the first wave!
- **Why you must NEVER use $\text{Var}(x) = \mathbb{E}[x^2] - (\mathbb{E}[x])^2$ in FP32**:
  Notice `main.cu` tests `fill_normal(hx, 50.0f, 2.0f)` (large mean offset $\mu = 50$, small standard deviation $\sigma = 2$):
  $$\mathbb{E}[x^2] = 2504, \qquad (\mathbb{E}[x])^2 = 2500$$
  Subtracting two nearly equal large FP32 numbers (`24` mantissa bits) destroys precision (**catastrophic cancellation**) and can even yield negative variance when $\mu \gg \sigma$!

---

## 2. Version-by-Version Optimization Ladder

### `v0_2pass_mean_var` — Numerically Safe 3-Read Baseline
1 block (`256` threads) per row $r$:
1. **Pass 1**: Read `xr[d]`, warp/block-reduce `sum`, broadcast `mean = sum / D`.
2. **Pass 2**: Read `xr[d]` again, accumulate `(xr[d] - mean) * (xr[d] - mean)`, warp/block-reduce `var_sum`, broadcast `inv_std = rsqrtf(var_sum / D + eps)`.
3. **Pass 3**: Read `xr[d]` a third time, read `gamma[d]` and `beta[d]`, write `yr[d]`.
- **Bottleneck**: At $D = 4096$ (`16 KiB`/row), 6 concurrent blocks per SM across 20 SMs (`120 × 16 KiB = 1.875 MiB`) contend heavily with the `2 MiB` L2 cache, causing partial L2 evictions and `~1.5×` excess GDDR6 traffic plus `4` `__syncthreads()` barriers per block.

### `v1_welford_online` — Single-Statistics-Pass Parallel Welford (Chan's Formula)
**Welford's Online Algorithm** maintains a 3-tuple $(n, \mu, M_2)$ where $M_2 = \sum_{i=1}^n (x_i - \mu)^2$:
- **Scalar update** (`welford_update`) when appending a single element $x$:
  ```cpp
  s.count += 1;
  float delta = x - s.mean;
  s.mean += delta / static_cast<float>(s.count);
  float delta2 = x - s.mean;
  s.m2 += delta * delta2;
  ```
- **Parallel associative merge** (`welford_combine`, Chan et al. 1979) for two disjoint subsets $A = (n_a, \mu_a, M_{2,a})$ and $B = (n_b, \mu_b, M_{2,b})$:
  $$\delta = \mu_b - \mu_a, \qquad n = n_a + n_b$$
  $$\mu = \mu_a + \delta \cdot \frac{n_b}{n}, \qquad M_2 = M_{2,a} + M_{2,b} + \delta^2 \cdot \frac{n_a n_b}{n}$$
  ```cpp
  if (b.count == 0) return a;
  if (a.count == 0) return b;
  int count = a.count + b.count;
  float delta = b.mean - a.mean;
  float frac_b = static_cast<float>(b.count) / static_cast<float>(count);
  float mean = a.mean + delta * frac_b;
  float m2 = a.m2 + b.m2 + delta * delta * static_cast<float>(a.count) * frac_b;
  return {mean, m2, count};
  ```
- **Warp & Block Reduction**:
  - `warp_reduce_welford` issues **three `__shfl_down_sync`** calls per step (`mean`, `m2`, `count`) and merges via `welford_combine`.
  - Lane 0 of each warp writes `WelfordState` (`12` bytes) to `__shared__ WelfordState smem[32]` (`384 B`), synchronizes once, and warp 0 merges the 8 warp states.
- **Benefit**: Cuts global reads of `X` from `3` passes to `2` passes while retaining full two-pass numerical stability!

### `v2_vec_welford_cached` — `float4` Vectorization + Shared-Memory Row Caching (`1R + 1W`)
Why read `X` from GDDR6 a second time during normalization when a `D = 4096` row is only **`16 KiB`**?
- `launch_layernorm` allocates `D * sizeof(float)` bytes of dynamic shared memory whenever `D <= 8192` (`<= 32 KiB`, well within `sm_86`'s `48 KiB` default /block and `100 KiB` /SM!).
- **Pass 1 (Global $\to$ Registers + SMEM)**:
  ```cpp
  float4 v = xr4[i];
  cache4[i] = v;             // Stash 16 bytes in on-chip SRAM!
  s = welford_update(s, v.x);
  s = welford_update(s, v.y);
  s = welford_update(s, v.z);
  s = welford_update(s, v.w);
  ```
- **Pass 2 (SMEM $\to$ Global)**:
  Reads `v = cache4[i]` via 128-bit `LDS.128` from SRAM, loads `gamma` and `beta` via `LDG.E.128.CONSTANT` from L1/L2, and writes `yr4[i]` via `STG.E.128`!
- **Graceful unaligned fallback**: Checks `((D & 3) == 0)` and 16-byte alignment on `xr`/`yr`, falling back to scalar SMEM caching for odd hidden sizes like `D = 33` or `D = 1025`.

---

## 3. `sm_86` Micro-Architecture, Occupancy & SASS Analysis

| Kernel Version | Regs / Thread | Static + Dyn SMEM (`D=4096`) | Block Size | Active Blocks / SM | Active Warps / SM | `sm_86` Occupancy | Key SASS Instructions |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `layernorm_v0_kernel` | 21 | 128 B | 256 (8w) | 6 | 48 / 48 | **100%** | `BAR.SYNC:4`, `LDG.E.CONSTANT:5`, `MUFU.RSQ:2` |
| `layernorm_v1_welford_kernel` | 24 | 384 B | 256 (8w) | 6 | 48 / 48 | **100%** | `BAR.SYNC:2`, `SHFL.DOWN:31`, `MUFU.RCP:13` |
| `layernorm_v2_cached_kernel` | 32 | `384 B + 16 KiB` = `16.38 KiB` | 256 (8w) | **6** (`98.25 KiB < 100 KiB`!) | **48 / 48** | **100%** | `LDG.E.128:3`, `STS.128:1`, `LDS.128:1`, `STG.E.128:1` |

> **Look at that `sm_86` SMEM fit on `v2`!**
> $6 \text{ blocks} \times 16{,}768 \text{ B} = \mathbf{100{,}608 \text{ B}} < 100 \text{ KiB} = 102{,}400 \text{ B}$! And $32 \text{ regs/thread} \le 40 \text{ regs/thread}$!
> That means `layernorm_v2_cached_kernel` achieves **100% warp occupancy (all 48 warps/SM active across 6 blocks)** while caching every active block's entire `4096`-float row in shared memory simultaneously!

---

## 4. Live RTX 3050 Ti Benchmark Results

| Version | Edge Shapes (`16×1` .. `64×4096`, $\mu=50$) | Max Abs Error | Median Latency (`128 MiB`) | Effective Bandwidth | % of Live D2D Ceiling (`20.54 GB/s`) | Speedup vs `v0` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0_2pass_mean_var` | PASS (`6/6`) | `5.960e-06` | `10.300 ms` | `13.03 GB/s` | 63.4% | `1.00×` |
| `v1_welford_online` | PASS (`6/6`) | **`3.576e-06`** | `9.431 ms` | `14.23 GB/s` | 69.3% | `1.09×` |
| `v2_vec_welford_cached` | PASS (`6/6`) | **`3.815e-06`** | **`6.591 ms`** | **`20.36 GB/s`** | **99.1%** | **`1.56×`** |

- **Why `max_rel` reaches `2.487` while `max_abs` is tiny (`3e-6`)**: When a normalized output $y_{r,d}$ happens to fall very close to `0.0` (e.g., `1e-6`), a `3e-6` FP32 rounding difference produces a large relative ratio while remaining exact to 6 decimal places (`check_close` uses `atol + rtol * |ref|`).
- **Bandwidth progression matches theory**:
  - `v1` (`2R + 1W` = `3×` bytes vs `2×` algorithmic bytes): $\frac{2}{3} \times 21.3 \text{ GB/s} \approx \mathbf{14.23 \text{ GB/s}}$.
  - `v2` (`1R + 1W` via `16 KiB` SMEM cache): jumps from `14.23 GB/s` straight to **`20.36 GB/s` (99.1% of empirical D2D ceiling, `1.43×` faster than `v1` and `1.56×` faster than `v0`)**!

---

## 5. Key Takeaways & Commands

1. **Use Parallel Welford (Chan's merge formula)** whenever variance is needed in FP32 — never $\mathbb{E}[x^2] - (\mathbb{E}[x])^2$.
2. **Exploit `sm_86`'s `100 KiB` SMEM/SM**: Caching a `16 KiB` hidden vector (`D = 4096`) eliminates the second GDDR6 read completely while preserving **100% occupancy (6 blocks/SM)**.
3. **Vectorize all four paths (`X` load, SMEM store/load, `gamma`/`beta` load, `Y` store)** with `float4`.

```bash
make run P=05_layernorm SOL=1 ARGS="--all-versions"
make ptx P=05_layernorm SOL=1
```
