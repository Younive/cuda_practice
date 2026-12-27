# Hints — 12 FlashDecoding (GQA KV-Cache Decode)

## Level 1 — Why Naive Decode Attention Starves the RTX 3050 Ti
- With `B = 1, H_q = 16`, launching 1 block per `(b, h_q)` launches only **16 blocks** on a **20-SM** GPU! Four SMs sit completely idle, and 1 block/SM has terrible memory latency hiding.
- **FlashDecoding** parallelizes along the long KV sequence dimension `S_kv`: divide `[0, S_kv)` into `NUM_SPLITS` chunks (e.g., `16` or `32`), launching `B * H_q * NUM_SPLITS` blocks in Stage 1 (`256+` blocks -> saturates all 20 SMs!).

## Level 2 — Exact Split-K Log-Sum-Exp Merge (Stage 2)
- Each split `s in [0, NUM_SPLITS)` computes for its KV slice:
  - `m_s`: max attention logit in split `s`
  - `l_s`: sum of `exp(logit - m_s)` in split `s`
  - `O_s[d]`: **normalized** (or unnormalized) weighted sum of `V` in split `s`: if unnormalized `O_s[d] = sum_t exp(logit_t - m_s) * V[t, d]`, then Stage 2 simply does:
    ```cpp
    m_global = max_s(m_s);
    l_global = sum_s(l_s * expf(m_s - m_global));
    O_final[d] = (sum_s(O_s[d] * expf(m_s - m_global))) / l_global;
    ```
  - Watch empty splits (when `S_kv < NUM_SPLITS`): set `m_s = -FLT_MAX, l_s = 0.0f, O_s[d] = 0.0f` and guard `l_s > 0.0f` before computing `expf(m_s - m_global)`.

## Level 3 — GQA Shared KV Pass & `float4` Coalescing (`v2`)
- Notice `K_cache` and `V_cache` have only `H_kv = 4` heads, shared across `H_q = 16` query heads (`group_size = 4`).
- In `v1`, all 4 query heads in a group independently read the same KV cache from GDDR6 -> **4x wasted bandwidth** (effective algorithmic bandwidth looks capped at 25%)!
- In `v2`, launch `grid = (NUM_SPLITS, H_kv, B)`! Load all `group_size` queries (`Q[b, h_kv*G + g, :]`) into shared memory once (`4 * 128 * 4 = 2 KiB`), then stream `K_cache[b, h_kv, t, :]` and `V_cache[b, h_kv, t, :]` with `float4` once, updating all `group_size` query heads' `(m, l, O)` in the same pass!
- Note: The harness passes a scratch workspace `float* workspace` (pre-allocated) to `launch_flash_decoding` so you do not call `cudaMalloc` inside the timed loop!
