# TensorFold Patch Stack (`carbon-v6-rtx`)

All patches apply cleanly in order on top of upstream [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) `1.3.8` (`c05d9ff3b879b94d2c7c0d35967b5b1536eeb7e0`).

## Application Order

1. `qwen4-base/` — Qwen4-35B-A3B architecture support (`-Dflashnext-shape=a3b`, 32 GDN value heads, 256 low-rank HC, DFlash2 + MTP).
2. `carbon-v1/` — Blackwell `sm_12x` W8A8 MXFP8 TC GEMM, W4A4 NVFP4 TC grouped experts, dense Q8 quantization, and compact head2.
3. `carbon-v2/` — Fused writeback+norm+Q8, fused GDN Q8, fused QSA TC, fast router, and `DENSE_Q8=4` (`lm_head` MXFP8).
4. `carbon-v3/` — Parallel-stream decode improvements and prefill MTP lean mode.
5. `carbon-v4/` — Shared-stream DFlash2 (`window_graph` parity + `graph_tail`) and `qmmf` half-tile extensions (`TF_QMMF_HALF_BN`).
6. `carbon-v5-rtx/` — **RTX 5090 (`sm_120a`, 170-SM) kernel & runtime optimizations** (8 files, `+123/-15` lines):
   - **256-CTA High-SM GDN Prefill + Fused `fn_gdn_norm_q8`** (`flashnext_batch.cu`, `cuda_batch_kernels.zig`, `cuda_gdn_fused.zig`, `cuda_batch.zig`).
   - **Single-GPU `round_graph` for `plain` (`--no-drafts`)** (`cuda_round_graph.zig`, `cuda_prompt.zig`).
   - **High-SM Auto-Tuning** (`cuda_hc_q8.zig`, `qmmf.zig`): disables low-CTA `HC_Q8_FUSE` on `>= 80` SMs and scales `qmmf` `half_below` to `3 × sms`.
7. `carbon-v6-rtx/` — **BF16 L2-Resident Chunkwise WY Tensor Core GDN Prefill + Unified `engine_paged` Pool + FP8 E4M3 Paged KV Cache** (14 files, `+722/-52` lines):
   - **BF16 L2-Resident Chunkwise WY `m16n8k16` Tensor Core GDN Prefill** (`flashnext_batch.cu`, `cuda_batch_kernels.zig`, `cuda_batch.zig`): Replaces the scalar GDN prefill recurrence on `sms >= 80` with a 2-kernel chunkwise WY algorithm (`fn_gdn_wy_prep` + `fn_gdn_wy_state`) using `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` Tensor Cores, 16×16 block-triangular exact FP32 $A^{-1}$ (3 barriers instead of 126), `dv_tile=32` (`128` CTAs), and 4,096-row super-chunks (`84 MB` BF16 `W+U+M` workspace reusing idle `s.y` scratch -> **zero extra VRAM**, 100% resident in the RTX 5090's 96 MB L2). Boosts `32K` cold prefill to **`17.5K–20.4K tok/s`** (`+18–34%` over `carbon-v4`).
   - **Unified `engine_paged` Pool (`TF_FLASHNEXT_KV_PAGES_ALL=1`)** (`cuda_lanes.zig`, `cuda_lanes_load.zig`, `cuda_kv_lanes.zig`, `cuda_kv_pool.zig`): Wires `engine_paged` and `streams + 1` pool lanes into `flashnext` (eliminating the wasted contiguous `CTX`-token reservation for stream 0), and accounts for external drafter per-stream fixed buffers on lane 0 in `served()`.
   - **FP8 E4M3 Paged KV Cache (`TF_FLASHNEXT_KV8=1`)** (`flashnext_attn.cu`, `flashnext_attn_lanes.cuh`, `flashnext_pages.cuh`, `flashnext_qsa_tile.cuh`, `cuda_pages.zig`, `cuda_snap.zig`, `environment.zig`): Stores paged K/V as FP8 E4M3 with per-token per-KV-head FP32 dynamic scales (`absmax / 448`) while keeping QSA indexer keys and pooled blocks in exact BF16. Encodes KV8 via negative `Pg.ptok` (zero ABI/glue changes), specializes `attn_chunks<..., KV8>` at compile time with hoisted shared-memory scales `key_sc[NB][2][TK]` and vectorized `uint4` + `__nv_cvt_fp8x2_to_halfraw2` dequantization. Cuts KV bytes/token by **42.6%** (`25.4 KiB → 14.61 KiB/tok` for DFlash2/MTP, `13.28 KiB/tok` for `plain`), unlocking **`128K`–`256K` context at `PAR=8`–`12`** on a single 32 GB RTX 5090 with verified **`20/20` exact retrieval** (`0.00` typo), **`177K` in-flight `c=8` exact**, and **`220K` single-stream exact**.

All high-SM GDN paths remain guarded by `sms >= 80`, leaving 48-SM DGX Spark (GB10 `sm_121a`) behavior unchanged.

## Negative A/B Results Explicitly Not Included

- **NVFP4 MoE register `Ring` (`__CUDA_ARCH__ >= 1200`):** Regressed `moe40` from `4.23 ms` to `5.35 ms` on RTX 5090 because GDDR7's higher latency requires the 4-stage `cp.async` pipeline (`D=4`).
- **Dropping `x` from `nvfp4_experts.cu` shared-memory `Ring`:** Regressed `n=8` `moe40` from `4.23 ms` to `4.66 ms` (`+0.43 ms`) despite higher occupancy.
- **Non-`cp.async` Split-K=8 / parallel-stream `hc_q8` decode:** Bit-exact, but `qmmf`'s 4-stage `cp.async` + Thread Block Cluster DSMEM reduction beat synchronous `__ldg` (`3.50 ms` vs `3.88 ms`).
- **512-CTA (`w2`) GDN prefill recurrence:** Measured `88.15 ms` vs `87.38 ms` for 256-CTA `fn_gdn_rows`.
- **`hcWritebackNorm` (`n >= 1`) in `cuda_batch_hc.zig`:** Regressed decode (`DFlash2` `524 → 469 tok/s`, `plain` `177 → 158 tok/s`) because `hcWritebackNorm` launches only 1 CTA/row (`1–8` CTAs on 170 SMs); kept at `n >= 64`.
- **FP32/TF32 Chunkwise WY GDN (`168 MB` workspace):** Spilled RTX 5090's 96 MB L2 (`11.2K–14.1K tok/s`) — replaced by our **BF16 L2-resident `84 MB` `m16n8k16` WY GDN** (`17.5K–20.4K tok/s`).
- **`TF_FLASHNEXT_FACT_ROWS=16`:** Regressed `MTP` `c=12` from `1,204.7` to `965.2 tok/s` (kept at `64`).
