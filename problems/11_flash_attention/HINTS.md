# Hints — 11 FlashAttention Forward

## Level 1 — Online Softmax Rescaling Across KV Blocks
- Standard attention materializes `S = QK^T` (`N x N`), runs softmax, then multiplies by `V`.
- FlashAttention tiles `Q` into blocks of `Br` rows and streams `K, V` in blocks of `Bc` rows into SRAM.
- For each query row `i`, maintain running `(m_i, l_i, O_i)` initialized to `(-FLT_MAX, 0.0f, 0.0f)`.
- After computing tile scores `S_ij = (Q_i . K_j) * scale` for `j in [0, Bc)` (setting `S_ij = -FLT_MAX` if out of bounds or `causal && global_k > global_q`):
  1. Tile max: `m_tile = max_j S_ij`
  2. New global max: `m_new = max(m_i, m_tile)`
  3. Rescale factor for previous accumulator: `alpha = expf(m_i - m_new)` (0 if `m_i == -FLT_MAX`)
  4. Tile probabilities: `p_ij = expf(S_ij - m_new)` (0 if masked) and `l_tile = sum_j p_ij`
  5. Update running state:
     ```cpp
     l_i = l_i * alpha + l_tile;
     O_i[d] = O_i[d] * alpha + sum_j(p_ij * V_j[d]);
     m_i = m_new;
     ```
  6. After **all** KV blocks finish, divide once: `O_i[d] /= l_i` (FlashAttention-2 deferred normalization!).

## Level 2 — FlashAttention-2 Loop Order & Causal Skip
- Launch `grid = (ceil(N / Br), B * H)`: each block owns a single `Q` tile (`Br` rows) for one `(b, h)` head and loops over `kv_start = 0, Bc, 2*Bc, ...`.
- **Causal early exit**: When `causal == true`, once `kv_start > q_block_start + Br - 1`, every key index in this tile and all future tiles is strictly greater than every query index in the block -> `break` immediately!
- Notice this skips ~50% of all KV tiles automatically.

## Level 3 — Warp-Cooperative Register `O` (`sm_86`)
- With `Br = 32, Bc = 32, D = 64` and `128` threads (`4` warps):
  - All 128 threads cooperatively load `Qs[32][64]`, `Ks[32][64]`, `Vs[32][64]` (`24 KiB` SMEM total -> easily allows 3 blocks/SM on `sm_86`'s 100 KiB SMEM/SM!).
  - Assign each warp `8` query rows (`r = warp_id * 8 + rr`).
  - For each row `r`, all 32 lanes compute `S[r][lane] = dot(Qs[r], Ks[lane]) * scale` simultaneously!
  - Compute `m_tile` and `l_tile` across all 32 lanes using `__shfl_xor_sync(0xffffffff, val, mask)` (full warp broadcast in 5 instructions, zero SMEM needed for reduction!).
  - Store `Ps[r][lane] = p_ij`, then each lane updates two output columns `o0[rr]` (`d = lane`) and `o1[rr]` (`d = lane + 32`) directly in registers!
  - Total `O` registers per thread: only `8 * 2 = 16` floats!
