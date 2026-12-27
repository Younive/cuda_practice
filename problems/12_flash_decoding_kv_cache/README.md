# 12 — FlashDecoding: Single-Token GQA Decode Attention over KV Cache

## Goal
Implement autoregressive LLM decode attention (`S_q = 1`) with **Grouped-Query Attention (GQA)**:
- `Q`: `[B, H_q, D]`
- `K_cache`, `V_cache`: `[B, H_kv, S_kv, D]` where `H_q` is a multiple of `H_kv` (`kv_head = q_head / (H_q / H_kv)`)
- `O`: `[B, H_q, D]`

Unlike prefill FlashAttention (compute-bound), single-token decode has `S_q = 1` -> arithmetic intensity ≈ `1 FLOP/byte` -> **strictly GDDR6 bandwidth-bound**, and launching only `B * H_q` blocks leaves SMs idle when `B = 1`!

## Shapes & Memory Budget
- Edge tests: `(B=1, H_q=8, H_kv=2, S_kv=137, D=64)`, `(B=2, H_q=16, H_kv=4, S_kv=513, D=128)`
- Benchmarks:
  - `B=1, H_q=16, H_kv=4, S_kv=8192, D=128` (`32 MiB` KV cache read)
  - `B=2, H_q=16, H_kv=4, S_kv=8192, D=128` (`64 MiB` KV cache read >> 2 MiB L2)

## Optimization Ladder (`--version`)
- **v0**: 1 block per `(b, h_q)` — underutilizes the 20 SMs when `B=1, H_q=16` and reads the shared KV head `H_q / H_kv = 4x` redundantly!
- **v1**: **FlashDecoding (Split-K across `S_kv`)** — Stage 1 launches `num_splits` blocks per `(b, h_q)` outputting partial `(m, l, O_partial)`; Stage 2 merges splits via log-sum-exp reduction
- **v2**: **GQA-Aware Split-K + `float4` Vectorized KV Loads** — each block owns `(b, h_kv, split)` and serves all `group_size = H_q / H_kv` query heads in a single KV-cache pass (cuts GDDR6 reads by `4x`!)

## Commands
```bash
make run P=12_flash_decoding_kv_cache ARGS="--version 0"
make run P=12_flash_decoding_kv_cache ARGS="--all-versions"
```
