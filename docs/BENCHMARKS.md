# RTX 5090 Benchmarks & Bottleneck Analysis (`carbon-v5-rtx`)

All benchmarks were measured on a single **ASUS TUF Gaming NVIDIA GeForce RTX 5090 (32 GB GDDR7, `sm_120a`, 170 SMs, 1,792 GB/s)** paired with an **AMD Ryzen 9 9950X3D (16C/32T)** and **61 GB system RAM** running **WSL2 Ubuntu 24.04** (Windows Driver `621.47`, CUDA `13.5` runtime, built with `nvcc 13.2.86` + Zig `0.17.0`).

- **Checkpoint:** [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) (`7d83fac3c8f038eebf69d6373e332853fb5001a7`)
- **DFlash2 Drafter:** [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`)
- **Context / VRAM:** `65,536` context (`22.84–23.49 GiB` model + engine window, fitting comfortably inside the `~30.0 GiB` free VRAM under Windows WDDM; bare-metal Linux frees an additional `~2.2 GiB`).
- **Peak GPU Power:** `473.6 W` (`99%` util, `52.5 °C`) via live Grafana Alloy telemetry.
- **Raw CSV:** [docs/data/bench.csv](data/bench.csv)

---

## 1. Headline Throughput (`carbon-v5-rtx`)

### Single-Stream (`c = 1`, `thinking = off`)

| Mode | Math `T=0` | Code `T=0` | Code `T=1.0` | Prose `T=0` | Prose `T=1.0` | Cold Prefill (`32K`) | VRAM (`CTX=65536`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`DFlash2` (`PAR=8`)** | **620.3 tok/s** *(589.1 on `bench_rtx_c1`)* | **524.4 tok/s** | **453.3 tok/s** | 249.6–259.3 tok/s | 224.6 tok/s | **14,861 tok/s** (`2.22 s`) | 23.27 GiB |
| **`MTP` (`PAR=12`)** | 335.6 tok/s | 302.9 tok/s | 293.4 tok/s | **263.9 tok/s** | **237.7 tok/s** | **15,479 tok/s** (`2.63 s` @ 40.6K) | 22.84 GiB |
| **`plain` (`--no-drafts`, `PAR=4`)** | 176.1 tok/s | 177.0 tok/s | 176.0 tok/s | 177.0 tok/s | 175.5 tok/s | **16,322 tok/s** (`2.49 s` @ 40.6K) | 23.49 GiB |

### Multi-Stream Aggregate Throughput (`T = 0`, `thinking = off`)

| Mode | `c = 4` Code | `c = 4` Prose | `c = 8` Code | `c = 8` Prose | `c = 12` Code | `c = 12` Prose |
|---|---:|---:|---:|---:|---:|---:|
| **`DFlash2` (`PAR=8`)** | **712.6 tok/s** (`187.6`/req) | 424.8 tok/s | 779.3 tok/s (`114.2`/req) | 600.1 tok/s | — | — |
| **`MTP` (`PAR=12`)** | 614.3 tok/s (`157.8`/req) | 461.6 tok/s | **947.7 tok/s** (`122.7`/req) | **740.4 tok/s** | **1,204.7 tok/s** (`102.8`/req) | **974.6 tok/s** (`83.5`/req) |
| **`plain` (`PAR=4`)** | 590.7 tok/s (`147.9`/req) | **573.3 tok/s** (`143.4`/req) | — | — | — | — |

### Cold Prefill Scaling

| Mode (`CHUNK_SOLO`) | ~2K Prompt | ~8K Prompt | ~32K Prompt |
|---|---:|---:|---:|
| **`DFlash2` (`4096`)** | 14,400 tok/s (`0.144 s` @ 2,049 tok) | 14,560 tok/s (`0.568 s` @ 8,202 tok) | 14,861 tok/s (`2.218 s` @ 32,772 tok) |
| **`MTP` (`4096`)** | 8,475 tok/s (`0.271 s` @ 2,294 tok) | 12,807 tok/s (`0.754 s` @ 9,654 tok) | 15,479 tok/s (`2.626 s` @ 40,644 tok) |
| **`plain` (`8192`)** | 12,084 tok/s (`0.190 s` @ 2,294 tok) | 15,079 tok/s (`0.640 s` @ 9,654 tok) | **16,322 tok/s** (`2.490 s` @ 40,644 tok) |

---

## 2. Long-Context Retrieval Fidelity (`fidelity_probe.py`, `T = 0`, `thinking = off`)

Verified on the live `carbon-v5-rtx` `DFlash2` server:

| Target Depth | Actual Prompt Tokens | Exact Matches | Near | Wrong | Typo Rate | TTFT | Total Latency |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `8,192` | `15,308` | **20 / 20** | 0 | 0 | **0.00** | 0.96 s | 1.1 s |
| `32,768` | `60,016` | **20 / 20** | 0 | 0 | **0.00** | 3.90 s | 3.9 s |

---

## 3. Before vs. After `carbon-v5-rtx`

| Workload | `carbon-v4` Default (unpatched) | `carbon-v4` Tuned Flags | **`carbon-v5-rtx` (Final)** | Total Gain |
|---|---:|---:|---:|---:|
| `plain` `c=1` (`--no-drafts`) | 93.8 tok/s | 93.8 tok/s | **177.0 tok/s** | **`+88.7%`** |
| `DFlash2` `c=1` Code `T=0` | 414.0 tok/s | 513.1 tok/s | **524.4 tok/s** | **`+26.7%`** |
| `DFlash2` `c=1` Math `T=0` (`bench_rtx_c1`) | ~460 tok/s | 569.3 tok/s | **589.1 tok/s** *(620.3 induction)* | **`+28.1%`** |
| `DFlash2` `32K` Cold Prefill | 13,277 tok/s | 13,277 tok/s | **14,861 tok/s** | **`+11.9%`** |
| `MTP` `c=12` Aggregate Code `T=0` | ~960 tok/s | 1,176.7 tok/s | **1,204.7 tok/s** | **`+25.5%`** |
| `MTP` `32K` Cold Prefill | 14,065 tok/s | 14,065 tok/s | **15,479 tok/s** | **`+10.1%`** |
| `plain` `32K` Cold Prefill | 15,049 tok/s | 15,049 tok/s | **16,322 tok/s** | **`+8.5%`** |

---

## 4. CUDA-Event Per-Stage GPU Profile (`sm_120a`, 170 SMs)

Measured with per-stage CUDA events (`WG=0`, `HC_Q8_FUSE=0`, `TF_QMMF_HALF_BN=1`, `DENSE_Q8=4`):

### Decode (`n = 8`, DFlash2 verification pass — eager GPU time)

| Stage | Time (ms) | Share | Bottleneck Root Cause |
|---|---:|---:|---|
| `moe40` (40 NVFP4 MoE layers) | `4.23 ms` | 37.0% | GDDR7 latency bound; `D=4` `cp.async` ring already fastest on `sm_120a` |
| `ahc + mhc` (80 Hyper-Connections) | `3.50 ms` | 30.6% | Fixed by disabling 33/64-CTA `hc_q8` in favor of `qmmf` 4-stage `cp.async` Cluster DSMEM (`+19–25%` vs default) |
| `gdn30` (30 Gated DeltaNet layers) | `2.49 ms` | 21.8% | `in_proj` + `out_proj` MXFP8 GEMMs (`half_below = 3 × sms` improves wave balance) |
| `attn10` (10 QSA attention layers) | `0.78 ms` | 6.8% | Already well-saturated |
| `head` + `ple` | `0.45 ms` | 3.9% | Compact `head2` + MXFP8 `lm_head` |
| **Total GPU (eager)** | **`11.44 ms`** | **100%** | Graphed wall is `~7.9–8.1 ms` incl. `0.61 ms` DFlash2 hold |

### Prefill (`n = 4096` chunk — `carbon-v4` vs `carbon-v5-rtx`)

| Stage | `carbon-v4` (32-CTA `fn_gdn_fused`) | `carbon-v5-rtx` (256-CTA `fn_gdn_rows` + `fn_gdn_norm_q8`) | Delta |
|---|---:|---:|---:|
| **`gdn30`** | `117.19 ms` (46.7%) | **`87.38 ms`** (39.5%) | **`-29.81 ms` (`-25.4%`)** |
| `ahc + mhc` | `47.22 ms` | `47.54 ms` | `+0.32 ms` |
| `moe40` | `44.11 ms` | `43.55 ms` | `-0.56 ms` |
| `attn10` | `40.10 ms` | `39.90 ms` | `-0.20 ms` |
| `ple + head` | `2.35 ms` | `2.28 ms` | `-0.07 ms` |
| **Total `n = 4096`** | **`250.96 ms`** | **`221.45 ms`** | **`-29.51 ms` (`-11.8%`)** |
