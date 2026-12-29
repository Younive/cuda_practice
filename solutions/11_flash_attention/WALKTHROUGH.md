# Walkthrough & Solution Explanation — 11 FlashAttention Forward (Tiled SRAM + Online Softmax)

Reference implementation: [`solutions/11_flash_attention/kernel.cu`](kernel.cu)
Harness & verification: [`problems/11_flash_attention/main.cu`](../../problems/11_flash_attention/main.cu)

---

## 1. Problem, Memory Complexity & `sm_86` Roofline

Compute exact Scaled Dot-Product Attention (both full and autoregressive causal) over $Q, K, V \in \mathbb{R}^{B \times H \times N \times D}$ ($D = 64$, FP32):
$$S = \frac{Q K^T}{\sqrt{D}} + M_{\text{causal}}, \qquad P = \text{softmax}_{\text{row}}(S), \qquad O = P V$$

### Why Unfused Attention Crashes 4 GiB VRAM and Wastes Bandwidth
- **Unfused HBM footprint**: Materializing $S$ and $P$ allocates $O(B H N^2)$ memory:
  - At benchmark $B=2, H=8, N=2048$: $S$ alone is $16 \times 2048^2 \times 4\text{ B} = \mathbf{256 \text{ MiB}}$ (and at $N=8192$, **`4.0 GiB` — instant OOM** on the RTX 3050 Ti's `4095.5 MiB` VRAM!).
- **FlashAttention HBM footprint**: **$O(B H N D)$ (`0` extra HBM bytes!)** — $Q, K, V, O$ at $N=2048, D=64$ are only `8 MiB` each (`32 MiB` total!), while all $32 \times 32$ score tiles live exclusively in on-chip SRAM/registers!
- **Arithmetic Intensity**:
  - Full attention FLOPs: $4 B H N^2 D$ (`2` for $QK^T$ + `2` for $PV$; causal is $\approx 2 B H N^2 D$).
  - At $N=1024, D=64$: $\text{AI} = \frac{4 N^2 D}{16 N D} = \frac{N}{4} = \mathbf{256 \text{ FLOP/byte}} \gg 30\text{–}50 \text{ FLOP/byte}$ ridge point $\implies$ **strictly compute-bound**!

---

## 2. Exact Online Softmax Rescaling Derivation

FlashAttention (Dao et al., *FlashAttention-2* deferred-division formulation) partitions $Q$ into row blocks of $B_r = 32$ and streams $(K, V)$ in blocks of $B_c = 32$. For each query row $i$, we maintain three running quantities:
- $m_i$: running maximum score seen so far (init $-\infty$)
- $\ell_i$: running denominator $\sum_{j \le \text{cur}} e^{S_{i,j} - m_i}$ (init $0$)
- $\tilde{O}_i \in \mathbb{R}^D$: **unnormalized** running output $\sum_{j \le \text{cur}} e^{S_{i,j} - m_i} V_j$ (init $\mathbf{0}$)

When processing a new KV tile $t$ with tile scores $S^{(t)}_{i, 0 \dots B_c - 1}$:
1. $m_{\text{tile}} = \max_j S^{(t)}_{i, j}, \qquad m_{\text{new}} = \max(m_i, m_{\text{tile}})$
2. Rescale factor for old state: $\alpha = e^{m_i - m_{\text{new}}}$ (guarded to `0` when $m_i = -\infty$)
3. Unnormalized tile weights: $\tilde{p}_{i, j} = e^{S^{(t)}_{i, j} - m_{\text{new}}}$ (`0` if masked), $\quad \ell_{\text{tile}} = \sum_j \tilde{p}_{i, j}$
4. **Exact single-multiply rescaling update**:
   $$\tilde{O}_i \leftarrow \alpha \, \tilde{O}_i + \sum_{j=0}^{B_c - 1} \tilde{p}_{i, j} V^{(t)}_j, \qquad \ell_i \leftarrow \alpha \, \ell_i + \ell_{\text{tile}}, \qquad m_i \leftarrow m_{\text{new}}$$
5. **Deferred epilogue normalization (once after all KV tiles finish!)**:
   $$O_i = \frac{\tilde{O}_i}{\ell_i}$$
   *(Notice FlashAttention-2 defers dividing by $\ell_i$ until the very end instead of dividing and re-multiplying by $\ell_i$ on every KV tile!)*

---

## 3. Version-by-Version Optimization Ladder

### `v0_sram_tiled_1thread_per_row` — Pedagogical 1-Thread-Per-Query-Row Baseline
- Launches `32` threads (`1` warp) per block (`Br = 32, Bc = 32, D = 64`), using `24 KiB` SMEM (`Qs[32][64]`, `Ks[32][64]`, `Vs[32][64]`).
- Thread `tx` (`0..31`) owns query row `q_start + tx` entirely by itself:
  - Loops serially over `j = 0..31` and `d = 0..63` to compute `scores[32]` and accumulate `o_reg[64]`.
- **Two Micro-Architectural Bottlenecks Revealed by `ptxas`**:
  1. **`256 bytes stack frame` (`lmem` local memory!)**: Because `D` and `tile_len` are runtime integers indexing `float o_reg[64]` and `float scores[32]`, `ptxas` allocates a **256-byte local stack frame** per thread rather than keeping everything purely in registers!
  2. **Low warp parallelism (`1` warp/block = max `16` blocks $\times$ `1` warp = `16/48` warps/SM, actually capped to `4` blocks = `4` warps/SM by `24 KiB` SMEM!)**: Only **4 warps/SM (8.3% occupancy!)** are active, leaving `sm_86`'s 4 warp schedulers stalled on instruction latency!

### `v1_fa2_warp_coop_causal_skip` — FlashAttention-2 Warp-Cooperative Kernel (`4` Warps/Block)
`v1` redesigns the thread-to-data mapping for `sm_86` (`128` threads = `4` warps per block, `Br = 32, Bc = 32, D = 64` compile-time `constexpr`):

```
Block: 4 Warps (128 Threads) -> Owns Qs[32][64] (8 Query Rows per Warp)
  For each row rr in 0..7 (qr = wid*8 + rr):
    1. QK^T Dot Product: Lane l (0..31) computes score(qr, l) = dot(Qs[qr], Ks[l]) via LDS.128!
    2. Online Softmax:   5x __shfl_xor_sync all-reduce max(m_tile) & sum(l_tile) across 32 lanes!
                         Store Ps[qr][lane] = p (padded Ps[32][33] -> 0 bank conflicts!)
    3. PV Accumulation:  Lane l updates ONLY 2 register columns:
                           o0[rr] -> output col d = lane
                           o1[rr] -> output col d = lane + 32
```

Why `v1` is **`2.27×` faster** than `v0` (with **`0 B` stack frame**):
1. **Register footprint slashed from `64` floats to `16` floats/thread (`0` stack frame!)**:
   Because all 32 lanes cooperate on each query row, each lane only stores `2` output columns (`lane` and `lane + 32`) across its `8` rows (`o0[8]` + `o1[8]` = `16` registers + `m_i[8]` + `l_i[8]` = `32` state registers; `72` total regs/thread, **`0` bytes stack frame, `0` spills**!).
2. **4× higher active warps/SM**:
   `28,800 B` (`28.1 KiB`) SMEM allows **`3` blocks/SM** (`84.4 KiB < 100 KiB` SMEM/SM) $\times$ `4` warps/block = **`12` warps/SM** (`3×` higher warp occupancy than `v0`!), and `128` threads load `Qs, Ks, Vs` cooperatively using 128-bit **`float4` (`LDG.E.128` / `STS.128`)**.
3. **Pure Warp-Shuffle Butterfly Softmax (`__shfl_xor_sync`, SASS `SHFL.BFLY`)**:
   Since `Bc = 32` equals warp size, lane `l` holds `score(qr, l)`. Five `__shfl_xor_sync` butterfly steps compute **and broadcast** `m_tile` and `l_tile` to all 32 lanes in registers with **zero `__syncthreads()`**!
4. **Causal Early-Exit Tile Skipping**:
   ```cpp
   int kv_limit = causal ? min(N, q_start + Br) : N;
   for (int kv_start = 0; kv_start < kv_limit; kv_start += Bc)
   ```
   All KV tiles with `kv_start >= q_start + Br` lie strictly above the causal diagonal ($k > q$) and are **never even loaded from GDDR6**, cutting causal execution time nearly in half!

---

## 4. `sm_86` Micro-Architecture, Occupancy & SASS Analysis

| Kernel Version | Regs / Thread | Stack Frame (`lmem`) | Static SMEM | Threads / Block | Blocks / SM | Active Warps / SM | Key SASS Profile |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `flash_attn_v0_kernel` | 80 | **256 B** | 24,576 B (`24 KiB`) | 32 (1w) | 4 | **4 / 48 (8.3%)** | `LDG.E:43`, `LDS.128:1024`, `FFMA:2122` |
| `flash_attn_v1_fa2_kernel` | **72** | **0 B** | 28,800 B (`28.1 KiB`) | 128 (4w) | **3** | **12 / 48 (25.0%)** | `LDG.E.128:12`, `SHFL.BFLY:80`, `FFMA:1085`, `MUFU.EX2:16` |

- Notice `Ps[Br][Bc + 1]` (`Ps[32][33]`) adds `+1` padding (`28,800 - 24,576 = 4,224 B`), ensuring broadcast/strided accesses across `Ps` incur zero bank conflicts while still fitting `3` blocks/SM inside `sm_86`'s `100 KiB` SMEM!

---

## 5. Live RTX 3050 Ti Benchmark Results

| Benchmark Case | `v0` Median (`TFLOP/s`) | `v1` (FA-2) Median (`TFLOP/s`) | `v1` Speedup vs `v0` | Extra HBM Used (vs Unfused) |
| :--- | :---: | :---: | :---: | :---: |
| Edge Cases (`N=64, 131, 256`, full & causal) | PASS (`max_abs <= 1.5e-7`) | PASS (`max_abs <= 1.2e-7`) | — | `0 B` |
| `B=2, H=8, N=1024, D=64` (**Full**) | `28.310 ms` (`0.15 TFLOP/s`) | **`12.473 ms` (`0.34 TFLOP/s`)** | **`2.27×`** | `0 B` (saves `64 MiB`) |
| `B=2, H=8, N=1024, D=64` (**Causal**) | `14.973 ms` (`0.14 TFLOP/s`) | **`6.539 ms` (`0.33 TFLOP/s`)** | **`2.29×`** | `0 B` (saves `64 MiB`) |
| `B=2, H=8, N=2048, D=64` (**Causal**) | `57.546 ms` (`0.15 TFLOP/s`) | **`25.751 ms` (`0.33 TFLOP/s`)** | **`2.23×`** | `0 B` (**saves `256 MiB`!**) |

- **Causal speedup check**: On `N = 1024`, enabling `causal = true` drops `v1` latency from `12.473 ms` down to **`6.539 ms` (`1.91×` speedup)** — nearly the ideal `2.0×` theoretical reduction (the remaining `~5%` is the diagonal block `kv_start == q_start` where lower-triangular entries compute and upper-triangular entries mask).
- **Next step to multi-TFLOP FlashAttention**: Replacing the FP32 `FFMA` dot-product loops with FP16 Tensor Core `mma.sync.m16n8k16` (`Lab 09`) turns `QK^T` and `PV` into `HMMA.16816.F32` warps — reaching multi-TFLOP/s FlashAttention-2 throughput!

---

## 6. Key Takeaways & Commands

1. **Online Softmax rescaling ($\tilde{O}_i \leftarrow \alpha \tilde{O}_i + \tilde{P}_{ij} V_j$) + deferred division ($O_i = \tilde{O}_i / \ell_i$)** eliminates the $O(N^2)$ attention matrix with **exact** FP32 accuracy (`max_abs ~ 1e-7`).
2. **Partition output columns across warp lanes (`o0[8], o1[8]`)** so `O` stays 100% in registers (`0 B` local stack frame) and `Bc = 32` softmax reduces purely via `__shfl_xor_sync`.
3. **Skip upper-triangular KV tiles (`kv_limit = q_start + Br`)** for an immediate **`1.91×` causal speedup**.

```bash
make run P=11_flash_attention SOL=1 ARGS="--all-versions"
make ptx P=11_flash_attention SOL=1
```
