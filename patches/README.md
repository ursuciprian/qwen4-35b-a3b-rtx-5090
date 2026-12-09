# TensorFold Patch Stack (`carbon-v5-rtx`)

All patches apply cleanly in order on top of upstream [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) `1.3.8` (`c05d9ff3b879b94d2c7c0d35967b5b1536eeb7e0`).

## Application Order

1. `qwen4-base/` — Qwen4-35B-A3B architecture support (`-Dflashnext-shape=a3b`, 32 GDN value heads, 256 low-rank HC, DFlash2 + MTP).
2. `carbon-v1/` — Blackwell `sm_12x` W8A8 MXFP8 TC GEMM, W4A4 NVFP4 TC grouped experts, dense Q8 quantization, and compact head2.
3. `carbon-v2/` — Fused writeback+norm+Q8, fused GDN Q8, fused QSA TC, fast router, and `DENSE_Q8=4` (`lm_head` MXFP8).
4. `carbon-v3/` — Parallel-stream decode improvements and prefill MTP lean mode.
5. `carbon-v4/` — Shared-stream DFlash2 (`window_graph` parity + `graph_tail`) and `qmmf` half-tile extensions (`TF_QMMF_HALF_BN`).
6. `carbon-v5-rtx/` — **RTX 5090 (`sm_120a`, 170-SM) kernel & runtime optimizations** (8 files, `+123/-15` lines):
   - **256-CTA High-SM GDN Prefill + Fused `fn_gdn_norm_q8`** (`flashnext_batch.cu`, `cuda_batch_kernels.zig`, `cuda_gdn_fused.zig`, `cuda_batch.zig`): On GPUs with `sm_count >= 80` (e.g. RTX 5090 = 170 SMs), switches `n >= 64` non-mark GDN prefill from 32-CTA `fn_gdn_fused` (which left 81% of SMs idle) to 256-CTA `fn_gdn_rows` paired with a new fused `fn_gdn_norm_q8` kernel that emits MXFP8 `(aq, as)` directly for `out_proj`. Cuts `gdn30` stage time on `n=4096` from `117.19 ms` to `87.38 ms` (`-25.4%`) and boosts cold prefill `+8.5%` to `+14.9%`.
   - **Single-GPU `round_graph` for `plain` (`--no-drafts`)** (`cuda_round_graph.zig`, `cuda_prompt.zig`): Removes the `e.collective != null` TP-only gate, falls back to `q.gen` as the sequence owner ID, and includes paged KV page count (`q.paged.ids.len`) in `round_graph.Key`. Jumps `plain` `c=1` decode from `93.8 tok/s` to **`177.0 tok/s` (`+89%`)** inside WSL2.
   - **High-SM Auto-Tuning** (`cuda_hc_q8.zig`, `qmmf.zig`): Automatically disables the GB10-tuned 33/64-CTA `HC_Q8_FUSE` kernel on GPUs with `>= 80` SMs unless explicitly overridden (favoring `qmmf`'s 4-stage `cp.async` + Cluster DSMEM path, which is `+19–25%` faster on 170 SMs), and scales `qmmf`'s default `half_below` threshold from `96` (`2 × 48` SMs) to `3 × sms` (`510` on RTX 5090).

All high-SM paths are guarded by `sms >= 80`, leaving 48-SM DGX Spark (GB10 `sm_121a`) behavior unchanged.

## Negative A/B Results Explicitly Not Included

- **NVFP4 MoE register `Ring` (`__CUDA_ARCH__ >= 1200`):** Regressed `moe40` from `4.23 ms` to `5.35 ms` on RTX 5090 because GDDR7's higher latency requires the 4-stage `cp.async` pipeline (`D=4`).
- **Dropping `x` from `nvfp4_experts.cu` shared-memory `Ring`:** Regressed `n=8` `moe40` from `4.23 ms` to `4.66 ms` (`+0.43 ms`) despite higher occupancy.
- **Non-`cp.async` Split-K=8 / parallel-stream `hc_q8` decode:** Bit-exact, but `qmmf`'s 4-stage `cp.async` + Thread Block Cluster DSMEM reduction beat synchronous `__ldg` (`3.50 ms` vs `3.88 ms`).
- **512-CTA (`w2`) GDN prefill recurrence:** Measured `88.15 ms` vs `87.38 ms` for 256-CTA `fn_gdn_rows` (already at compute/L2 ceiling on 256 CTAs).
