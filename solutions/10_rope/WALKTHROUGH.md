# Walkthrough & Solution Explanation — 10 Fused Rotary Positional Embedding (RoPE)

Reference implementation: [`solutions/10_rope/kernel.cu`](kernel.cu)
Harness & verification: [`problems/10_rope/main.cu`](../../problems/10_rope/main.cu)

---

## 1. Problem & `sm_86` Roofline Model

Apply **LLaMA / GPT-NeoX split-half Rotary Positional Embedding (RoPE)** **in-place** to both Query $Q \in \mathbb{R}^{B \times S \times H_q \times D}$ and Key $K \in \mathbb{R}^{B \times S \times H_{kv} \times D}$ using precomputed tables $\cos, \sin \in \mathbb{R}^{S \times (D/2)}$:
$$\begin{bmatrix} x'_i \\ x'_{i + D/2} \end{bmatrix} = \begin{bmatrix} \cos\theta_{s, i} & -\sin\theta_{s, i} \\ \sin\theta_{s, i} & \cos\theta_{s, i} \end{bmatrix} \begin{bmatrix} x_i \\ x_{i + D/2} \end{bmatrix}, \qquad 0 \le i < \frac{D}{2}$$

### Why Split-Half Layout Beats Interleaved Layout on GPUs
- **Interleaved convention** (`GPT-J`: pairs $(2i, 2i+1)$) forces scalar striding or `float2` de-interleaving.
- **Split-half convention** (`LLaMA / Qwen / Mistral`: pairs $(i, i + D/2)$) stores the first half $x[0 \dots D/2 - 1]$ and second half $x[D/2 \dots D - 1]$ as **two contiguous sub-vectors**! For typical head dimensions $D \in \{64, 128\}$, $D/2 \in \{32, 64\}$ is a multiple of `4` (`16` bytes), unlocking clean 128-bit **`float4` (`LDG.E.128` / `STG.E.128`)** loads and stores on both halves simultaneously!

### Memory Traffic & GQA Sharing Opportunity
At the benchmark shape ($B=4, S=2048, H_q=16, H_{kv}=4, D=128$ FP32):
- `Q` = `64 MiB` (`64 MiB` read + `64 MiB` in-place write = `128 MiB`)
- `K` = `16 MiB` (`16 MiB` read + `16 MiB` in-place write = `32 MiB`)
- Total Q+K traffic = **`160 MiB`** ($\gg 2 \text{ MiB}$ L2), with arithmetic intensity $\frac{6 \text{ FLOP}}{16 \text{ B}} = 0.375 \text{ FLOP/byte}$ (**strictly GDDR6 bandwidth-bound**).
- Notice all $H_q + H_{kv} = 20$ heads at token $(b, s)$ share the **exact same** `cos_table[s, :]` (`256 B`) and `sin_table[s, :]` (`256 B`)!

---

## 2. Version-by-Version Optimization Ladder

### `v0_separate_scalar` — Two Kernel Launches + Expensive Flat-Index Modulo/Division
```cpp
rope_v0_single_kernel<<<(q_pairs + 255) / 256, 256>>>(Q, cos_table, sin_table, B, S, H_q, D);
rope_v0_single_kernel<<<(k_pairs + 255) / 256, 256>>>(K, cos_table, sin_table, B, S, H_kv, D);
```
- Launches two separate kernels (paying inter-kernel launch/tail latency).
- Every thread reconstructs `(i, head_idx, s)` from a flat 64-bit `idx` via three 64-bit integer divisions/modulos (`idx % half`, `idx / half`, `(head_idx / H) % S`) — emitting **`5` `MUFU.RCP` SFU instructions** in SASS!
- Re-reads `cos_t` and `sin_t` independently in both `Q` and `K` launches via narrow 32-bit `LDG.E.CONSTANT`.

### `v1_fused_qk_smem_cs` — Single-Launch Q+K Fusion + `512 B` Shared-Memory `cos/sin` Cache
Maps **1 thread block (`256` threads) per token `(b, s)`** (`grid = B * S = 8192` blocks across `20` SMs):
1. **Cooperative SMEM stage of `cos[s]` and `sin[s]` (`D * 4` bytes = `512 B` at `D = 128`)**:
   ```cpp
   int token_idx = blockIdx.x; // 0 .. B*S - 1
   int s = token_idx % S;
   for (int i = threadIdx.x; i < half; i += blockDim.x) {
       s_cos[i] = cos_t[static_cast<size_t>(s) * half + i];
       s_sin[i] = sin_t[static_cast<size_t>(s) * half + i];
   }
   __syncthreads();
   ```
   `cos[s]` and `sin[s]` are read from global/L2 **once per token** and reused across all $H_q + H_{kv} = 20$ heads from conflict-free SRAM!
2. **Unified `H_q + H_kv` Head Loop**:
   ```cpp
   int total_pairs = (H_q + H_kv) * half; // 20 * 64 = 1280 pairs/token
   for (int p = threadIdx.x; p < total_pairs; p += blockDim.x) {
       int h = p / half;
       int i = p % half;
       float* ptr = (h < H_q)
           ? (Q + (static_cast<size_t>(token_idx) * H_q + h) * D)
           : (K + (static_cast<size_t>(token_idx) * H_kv + (h - H_q)) * D);
       float x0 = ptr[i];
       float x1 = ptr[i + half];
       ptr[i]        = x0 * s_cos[i] - x1 * s_sin[i];
       ptr[i + half] = x1 * s_cos[i] + x0 * s_sin[i];
   }
   ```
   - Notice the **in-place hazard rule**: BOTH `x0` and `x1` are loaded into registers *before* writing `ptr[i]` or `ptr[i + half]`.

### `v2_fused_qk_float4` — 128-Bit `float4` (`4` Rotation Pairs / Thread Instruction)
When `D % 8 == 0` (`half = D / 2` divisible by `4`, true for `D = 64, 96, 128`!):
- Loads `s_cos4` and `s_sin4` into SMEM via `LDG.E.128.CONSTANT` / `STS.128`.
- Each thread processes **`4` rotation pairs (`8` floats = `32` bytes)** per iteration:
  - `2` `LDG.E.128` (`x0 = ptr0[i4]`, `x1 = ptr1[i4]`)
  - `2` `LDS.128` (`c = s_cos4[i4]`, `sn = s_sin4[i4]`)
  - `8` `FMUL` + `8` `FFMA`
  - `2` `STG.E.128` (`ptr0[i4] = o0`, `ptr1[i4] = o1`)
- At `H_q + H_kv = 20` and `D = 128` (`half4 = 16`), `total_vec = 20 * 16 = 320` `float4` pairs per token — cleanly handled in 2 passes by a `256`-thread block (or `160`-thread block)!

---

## 3. `sm_86` Micro-Architecture, Occupancy & SASS Analysis

| Kernel Version | Regs / Thread | Dyn SMEM (`D=128`) | Spills | Block Size | Blocks / SM | `sm_86` Occupancy | Key SASS Profile |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `rope_v0_single_kernel` | 24 | 0 B | 0 B | 256 (8w) | 6 | **100%** (48w) | `MUFU.RCP:5` (64-bit div!), `LDG.E:2`, `STG.E:2` |
| `rope_v1_fused_kernel` | 20 | 512 B | 0 B | 256 (8w) | 6 (`3 KiB` SMEM) | **100%** (48w) | `MUFU.RCP:2`, `LDG.E:2`, `LDS:2`, `STG.E:2` |
| `rope_v2_fused_float4_kernel` | 36 | 512 B | 0 B | 256 (8w) | 6 (`36 <= 40` regs!) | **100%** (48w) | `LDG.E.128:2`, `LDS.128:2`, `FFMA:8`, `STG.E.128:2` |

- `rope_v2_fused_float4_kernel` stays at `36` registers/thread (`<= 40`), maintaining **100% occupancy (48 warps/SM across 6 blocks)** while upgrading every single global and shared memory transaction to 128-bit width!

---

## 4. Live RTX 3050 Ti Benchmark Results

| Version | Edge Shapes (`D=64, 128, 96`) | Max Abs Error | Median Latency (`160 MiB` R+W) | Effective Q+K Bandwidth | % of Live D2D Ceiling (`20.54 GB/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v0_separate_scalar` | PASS (`6/6`) | `2.384e-07` | `8.619 ms` | `19.47 GB/s` | 94.8% |
| `v1_fused_qk_smem_cs` | PASS (`6/6`) | `2.384e-07` | `8.412 ms` | `19.94 GB/s` | 97.1% |
| `v2_fused_qk_float4` | PASS (`6/6`) | `2.384e-07` | **`8.365 ms`** | **`20.06 GB/s`** | **97.7%** |

- Notice `v0` -> `v1` -> `v2` steadily closes the gap toward the `20.54 GB/s` empirical D2D ceiling (`19.47` -> `19.94` -> `20.06 GB/s`, where the remaining `~2%` is the unavoidable `4 MiB` `cos/sin` table read across `S = 2048` positions, which is excluded from the `160 MiB` Q+K numerator!). Including the `2 MiB` `cos` + `2 MiB` `sin` read (`164 MiB` physical traffic), `v2` actually transfers $164 \text{ MiB} / 8.365 \text{ ms} = \mathbf{20.56 \text{ GB/s}}$ (**100% bus saturation**)!

---

## 5. Key Takeaways & Commands

1. **Fuse `Q` and `K` across `(b, s)` tokens**: Sharing `cos[s]` and `sin[s]` in `512 B` of SMEM across all `H_q + H_kv` GQA heads eliminates redundant table reads and a second kernel launch.
2. **Exploit split-half contiguity with `float4`**: Both `[0, D/2)` and `[D/2, D)` align cleanly to 16-byte boundaries whenever `D % 8 == 0` (`D = 64, 96, 128`).

```bash
make run P=10_rope SOL=1 ARGS="--all-versions"
make ptx P=10_rope SOL=1
```
