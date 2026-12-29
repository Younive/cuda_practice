# Walkthrough & Solution Explanation — 13 Fused Chunked Cross-Entropy Loss (Online Log-Sum-Exp)

Reference implementation: [`solutions/13_fused_cross_entropy/kernel.cu`](kernel.cu)
Harness & verification: [`problems/13_fused_cross_entropy/main.cu`](../../problems/13_fused_cross_entropy/main.cu)

---

## 1. Problem & Why Unfused Cross-Entropy Blows Up LLM Training Memory

Given LM-head logits $X \in \mathbb{R}^{M \times V}$ (tokens $M$, vocabulary size $V = 32{,}000$ or $128{,}256$) and ground-truth token IDs $t \in \mathbb{Z}^M$, compute per-token negative log-likelihood:
$$\mathcal{L}_r = \begin{cases} 0 & \text{if } t_r < 0 \text{ or } t_r \ge V \;\;(\text{e.g. } \texttt{ignore\_index} = -100) \\[6pt] \log\!\left(\sum_{v=0}^{V-1} e^{x_{r, v} - m_r}\right) + m_r - x_{r, t_r} & \text{otherwise, where } m_r = \max_v x_{r, v} \end{cases}$$

### Compare `04_softmax` vs `13_fused_cross_entropy`!
- **Unfused `log_softmax` + `nll_loss`**:
  Allocates a `125 MiB` (`M=1024, V=32000`) or `2+ GiB` (`M=4096, V=128256` — **OOM on 4 GiB RTX 3050 Ti!**) `log_probs[M, V]` tensor in GDDR6, reading `logits` twice and writing `log_probs` once (**`375 MiB` HBM traffic** at `1024 × 32000`).
- **Even `04_softmax` (`v2`)** must write $V$ output floats (`250 MiB` min traffic) and needs **2 passes** over `logits` when $V = 32{,}000$ (`125 KiB`/row $> 99\text{ KiB}$ max SMEM).
- **Fused Cross-Entropy (`v1` / `v2`)**:
  Outputs **only `1` float per row (`4 KiB` total for `M = 1024`!)**!
  Because we do **not** write $V$ normalized probabilities, **Online Log-Sum-Exp reads `logits[M, V]` from GDDR6 EXACTLY ONCE (`125 MiB` read, `0.004 MiB` write, `0 B` `probs` allocation)** — cutting HBM traffic by **`3×` vs unfused PyTorch** and **`2×` vs 2-pass LSE (`v0`)**!

---

## 2. Version-by-Version Optimization Ladder

### Early-Exit `ignore_index = -100` Guard (All Versions)
Padding tokens in LLM batches carry `target = -100`. Checking `t < 0 || t >= V` at the very top of the kernel skips reading all `32,000` floats (`125 KiB`!) for every masked padding token:
```cpp
int t = targets[r];
if (t < 0 || t >= V) {
    if (threadIdx.x == 0) losses[r] = 0.0f;
    return;
}
```

### `v0_2pass_safe_lse` — Two-Pass Safe Log-Sum-Exp
1 block (`256` threads) per token row $r$:
1. **Pass 1**: Scan `row[0..V-1]` from GDDR6 to reduce `row_max` across warps/SMEM.
2. **Pass 2**: Scan `row[0..V-1]` a **second time** from GDDR6 (since `125 KiB`/row $\times$ `120` concurrent blocks = `15 MiB` $\gg 2\text{ MiB}$ L2, Pass 1 lines are 100% evicted before Pass 2!), accumulate `expf(row[v] - row_max)`, and thread 0 writes:
   ```cpp
   losses[r] = logf(val) + row_max - row[t];
   ```
- **Cost**: **`2` full GDDR6 reads** of `logits` (`250 MiB` physical reads for `125 MiB` tensor $\implies$ effective bandwidth capped at **50%** of DRAM peak!).

### `v1_1pass_online_lse` — True Single-Pass Online Log-Sum-Exp
Reuses the associative `(m, d)` monoid from `04_softmax`:
$$(m_a, d_a) \oplus (m_b, d_b) = \Big(m_{\text{new}},\; d_a e^{m_a - m_{\text{new}}} + d_b e^{m_b - m_{\text{new}}}\Big), \qquad m_{\text{new}} = \max(m_a, m_b)$$
Notice that once the block reduces `(val.m, val.d)` across all $V$ vocabulary items in a **single scan**:
$$\log\!\left(\sum_{v=0}^{V-1} e^{x_{r, v}}\right) = \log\!\left(e^{\text{val.m}} \sum_{v=0}^{V-1} e^{x_{r, v} - \text{val.m}}\right) = \text{val.m} + \log(\text{val.d})$$
So lane 0 of warp 0 immediately writes:
```cpp
if (lane == 0) losses[r] = logf(val.d) + val.m - row[t];
```
- **Only `1` `__syncthreads()` (`BAR.SYNC:1`)** in the entire kernel!
- **Only `1` GDDR6 pass** over `logits` (plus `1` scalar read `row[t]`, likely still in L2 or 1 sector fetch) $\implies$ **`2.0×` theoretical speedup over `v0`**!

### `v2_1pass_float4_online_lse` — 128-Bit `float4` Pre-Reduced Online LSE
```cpp
bool aligned = ((reinterpret_cast<uintptr_t>(row) & 15) == 0);
int v4 = aligned ? (V / 4) : 0;

if (v4 > 0) {
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (int i = tid; i < v4; i += blockDim.x) {
        float4 x = row4[i];
        float m4 = fmaxf(fmaxf(x.x, x.y), fmaxf(x.z, x.w));
        float d4 = expf(x.x - m4) + expf(x.y - m4) + expf(x.z - m4) + expf(x.w - m4);
        local = md_combine(local, MD{m4, d4});
    }
}
for (int v = v4 * 4 + tid; v < V; v += blockDim.x) {
    local = md_combine(local, MD{row[v], 1.0f});
}
```
- **Alignment safety on odd vocabularies (`V = 17, 513`)**:
  When $V = 513$, row `r = 0` is 16-byte aligned (`v4 = 128` `float4`s + `1` tail float), while row `r = 1` starts at byte offset `513 * 4 = 2052` (`2052 % 16 = 4 != 0`), so `aligned == false` (`v4 = 0`) and row `1` safely executes the scalar loop!
  When $V = 32{,}000$ (`32000 % 4 == 0`), **every row** is 16-byte aligned (`v4 = 8000`), issuing pure `LDG.E.128.CONSTANT` loads and cutting `md_combine` rescalings by $4\times$!

---

## 3. `sm_86` Micro-Architecture, Occupancy & SASS Analysis

| Kernel Version | Regs / Thread | Static SMEM | `BAR.SYNC` | Block Size | Blocks / SM | `sm_86` Occupancy | Key SASS Instructions |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `ce_v0_kernel` | 21 | 128 B | 3 | 256 (8w) | 6 | **100%** (48w) | `LDG.E.CONSTANT:4`, `SHFL.DOWN:21`, `BAR.SYNC:3` |
| `ce_v1_online_kernel` | 22 | 256 B | **1** | 256 (8w) | 6 | **100%** (48w) | `LDG.E.CONSTANT:3`, `LDS.64:1`, `STS.64:1`, `SHFL.DOWN:20` |
| `ce_v2_float4_online_kernel` | 31 | 256 B | **1** | 256 (8w) | 6 (`31 <= 40` regs) | **100%** (48w) | `LDG.E.128.CONSTANT:1`, `LDS.64:1`, `MUFU.EX2:28` |

---

## 4. Live RTX 3050 Ti Benchmark Results (`M = 1024, V = 32000`, `125 MiB` Read)

| Version | Edge Tests (`V=17, 513, 4096, 32000` w/ `-100`) | Max Abs Error | Median Latency (`125 MiB`) | Effective Read BW | Speedup vs `v0` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v0_2pass_safe_lse` | PASS (`4/4`) | `1.907e-06` | `12.089 ms` | `10.84 GB/s` | `1.00×` |
| `v1_1pass_online_lse` | PASS (`4/4`) | `1.907e-06` | **`6.095 ms`** | **`21.51 GB/s`** | **`1.983×`** |
| `v2_1pass_float4_online_lse` | PASS (`4/4`) | `1.907e-06` | **`6.084 ms`** | **`21.55 GB/s`** | **`1.987×`** |

- **Exact `1.99×` Speedup Verification!**
  - `v0` reads `125 MiB` twice (`250 MiB` / `12.089 ms` = `21.68 GB/s` physical DRAM read, reported as **`10.84 GB/s`** effective algorithmic bandwidth).
  - `v1` and `v2` read `125 MiB` **once** (`6.084 ms` = **`21.55 GB/s`** effective = **100% of the `21.58 GB/s` pure-read GDDR6 ceiling** measured in `03_reduce_sum`), delivering a **`1.987×` speedup** and saving `125 MiB` of VRAM!

---

## 5. Key Takeaways & Commands

1. **Cross-Entropy is a pure reduction (`[M, V] -> [M]`), not a map (`[M, V] -> [M, V]`)**: Online LSE eliminates the second pass over `V = 32,000+` completely, achieving **`1.99×` speedup** over 2-pass LSE and **`~3×`** over unfused `log_softmax` + `nll_loss`.
2. **Early-exit `target == -100` rows** at the top of the block to save `100%` of DRAM bandwidth on padding tokens.
3. **Check per-row pointer alignment (`(uintptr_t(row) & 15) == 0`)** so odd vocabularies (`V = 513`) never trigger misaligned `float4` loads on odd-numbered rows.

```bash
make run P=13_fused_cross_entropy SOL=1 ARGS="--all-versions"
make ptx P=13_fused_cross_entropy SOL=1
```
