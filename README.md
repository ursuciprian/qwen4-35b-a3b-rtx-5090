# Qwen4-35B-A3B NVFP4 on a Single RTX 5090 (`carbon-v6-rtx`)

High-throughput, long-context OpenAI-compatible inference stack for **Qwen4-35B-A3B NVFP4** on a single **32 GB NVIDIA RTX 5090 (`sm_120a`, 170 SMs, 1,792 GB/s GDDR7)** powered by **TensorFold `carbon-v6-rtx`**—running natively on Linux or inside **Windows 11 WSL2**.

- **Up to `632 tok/s`** single-stream decode (`DFlash2` Math `T=0` BF16; **`575 tok/s` Math / `519 tok/s` Code** at **`128K` `PAR=8`** FP8 KV)
- **Up to `1,343 tok/s` aggregate** across 12 concurrent streams at **`128K` context** (`MTP`, `PAR=12`, `121.5 tok/s` per stream — **`+11.5%`** over `v5` at 2× the context!)
- **`181–193 tok/s` plain decode (`--no-drafts`)** via single-GPU CUDA Graph capture (**`+106%`** over `carbon-v4`), **`942 tok/s`** at `c=8` (`256K` context)
- **Up to `20,408 tok/s` cold prefill** (`17.5K–19.1K tok/s` at `128K–256K` FP8 KV, `32K` prompt in **`1.62–1.88 s`**) via **BF16 L2-resident Chunkwise WY `m16n8k16` Tensor Core GDN prefill**
- **`128K`–`256K` context at `PAR=8–12`** on a single 32 GB GPU (even inside WSL2!) via **unified `engine_paged` pooling + FP8 E4M3 paged KV cache (`14.61 KiB/tok`, BF16 indexer keys)**
- **Verified `20/20` exact retrieval fidelity** (`0.00` typo) at **8K (15.2K tok)** and **32K (60.0K tok)**, **`8/8` exact across `177,177` simultaneous in-flight `c=8` tokens**, and exact single-stream needle retrieval at **`115K`** and **`220K` tokens**!

---

## Performance Summary (Single RTX 5090 32 GB, WSL2)

| Serving Mode | Context (`PAR`) | KV Pool (WSL2) | `c=1` Math / Code `T=0` | Peak Multi-Stream (`T=0`) | Cold Prefill (`32K`) |
|---|---|---:|---:|---:|---:|
| **`dflash2`** *(default)* | **`128K`** (`PAR=8`) | `5.17 GiB` (`371K` tok) | **575.2 / 519.1 tok/s** | **829.4 tok/s** (`c=8`) | **17,496 tok/s** (`1.88 s`) |
| **`dflash2-256k`** | **`256K`** (`PAR=8`) | `6.23 GiB` (`447K` tok) | 517.6 / 452.1 tok/s | 744.1 tok/s (`c=8`) | 12,769 tok/s (`2.58 s`) |
| **`mtp`** | **`256K`** (`PAR=8`) | `6.36 GiB` (`457K` tok) | 341.0 / 335.7 tok/s | **1,033.6 tok/s** (`c=8`) | **18,696 tok/s** (`1.76 s`) |
| **`mtp-128k`** | **`128K`** (`PAR=12`) | `6.40 GiB` (`459K` tok) | 354.4 tok/s | **1,343.3 tok/s** (`c=12`) | **18,665 tok/s** (`1.77 s`) |
| **`plain`** (`--no-drafts`) | **`256K`** (`PAR=8`) | `7.56 GiB` (`596K` tok) | 175.9 / 180.6 tok/s | **941.7 tok/s** (`c=8`) | **19,065 tok/s** (`1.73 s`) |
| **`dflash2-bf16`** *(peak `c=1`)* | `64K` (`PAR=8`) | BF16 | **632.3 / 526.4 tok/s** | — | **17,798 tok/s** (`1.85 s`) |
| **`plain-bf16`** *(peak raw)* | `64K` (`PAR=4`) | BF16 | 191.0 / **193.0 tok/s** | — | **20,408 tok/s** (`1.62 s`) |

Full benchmark tables, fidelity probes (`8K`/`32K`/`115K`/`220K`/`c=8 177K`), and WSL2 vs bare-metal Linux KV pool projections: **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**

---

## What `carbon-v5-rtx` + `carbon-v6-rtx` Optimize for RTX 5090 (`sm_120a`)

1. **BF16 L2-Resident Chunkwise WY `m16n8k16` Tensor Core GDN Prefill (`carbon-v6-rtx`, `+18–35%` prefill):** Replaces the scalar GDN prefill recurrence on `sms >= 80` with a 2-kernel chunkwise WY algorithm (`fn_gdn_wy_prep` + `fn_gdn_wy_state`) using Blackwell BF16 Tensor Cores, parallel 16×16 block-triangular exact FP32 $A^{-1}$, `dv_tile=32` (`128` CTAs), and `<= 4096`-row super-chunks (`84 MB` BF16 `W+U+M` workspace reusing idle `s.y` scratch -> **zero extra VRAM**, 100% resident in the RTX 5090's 96 MB L2). Pushes `32K` cold prefill up to **`20,408 tok/s`**.
2. **FP8 E4M3 Paged KV Cache + Unified `engine_paged` Pool (`carbon-v6-rtx`, `4×` context at `PAR=8`):**
   - Wires `engine_paged` (`TF_FLASHNEXT_KV_PAGES_ALL=1`) and `streams + 1` pool lanes into `flashnext`, eliminating the wasted contiguous `CTX`-token reservation for stream 0.
   - Adds `TF_FLASHNEXT_KV8=1` storing paged K/V as **FP8 E4M3 + per-head-token FP32 dynamic scales** while keeping **QSA sparse indexer keys in exact BF16**. Uses compile-time `attn_chunks<..., KV8>` specialization, hoisted shared-memory scales `key_sc[NB][2][TK]`, and vectorized `uint4` + `__nv_cvt_fp8x2_to_halfraw2` dequantization. Cuts KV bytes/token by **42.6%** (`14.61 KiB/tok`), unlocking **`128K`–`256K` at `PAR=8–12`** with **`20/20` exact retrieval** and **higher `c=8`/`c=12` throughput** (`1,343 tok/s` MTP `c=12`, `829 tok/s` DFlash2 `c=8`).
3. **Single-GPU `round_graph` for `plain` (`carbon-v5-rtx`, `+106%` decode):** Enables `TF_FLASHNEXT_DECODE_GRAPH=1` on single-GPU, jumping `plain` `c=1` from `93.8 tok/s` to **`181–193 tok/s`**.
4. **High-SM Auto-Tuning (`carbon-v5-rtx`, `+19–25%` decode):** Automatically disables low-CTA `HC_Q8_FUSE` on `>= 80` SMs in favor of `qmmf`'s 4-stage `cp.async` + Cluster DSMEM path, and scales `qmmf` `half_below` to `3 × sms`.

Details & negative A/B experiments documented in **[patches/README.md](patches/README.md)**.

---

## Prerequisites

- **GPU:** NVIDIA RTX 5090 32 GB (`sm_120a`) — Driver `570+` (`CUDA 12.8+` / `13.x` recommended)
- **System RAM:** **48+ GB** recommended (`61+ GB` ideal) so the `19.1 GiB` n-gram/PLE table stays warm in Linux page cache (`TF_FLASHNEXT_TABLE_WARM=1`). On WSL2, ensure `.wslconfig` grants at least `48GB` memory.
- **Disk:** `~55 GB` free for the NVFP4 checkpoint (`47.0 GB`) + DFlash2 drafter (`754 MB`) + build tree.
- **Build tools:** Docker (uses `nvidia/cuda:13.2.0-devel-ubuntu24.04` by default) or local CUDA `13.2+` `nvcc` (`USE_DOCKER=0`), `git`, `curl`, `tar`.

---

## Quick Start

### 1. Download the Checkpoints

```bash
pip install -U huggingface_hub
hf download RadixArk/Qwen4-35B-A3B-NVFP4
hf download RadixArk/Qwen4-35B-A3B-Dflash2
```

### 2. Build `tensorfold-native` (`sm_120a`)

```bash
./scripts/build-sm120.sh
```

This downloads Zig `0.17.0`, clones upstream TensorFold (`ashhart/TensorFold` @ `c05d9ff3`), applies the full `qwen4-base` → `carbon-v1..v4` → `carbon-v5-rtx` → `carbon-v6-rtx` patch stack, and compiles `.build-rtx5090/tensorfold/zig-out-sm120/native/bin/tensorfold-native` (`~158 MB`, links only `libc.so.6`).

> **Tip:** If you already have CUDA `13.2+` `nvcc` installed locally on bare-metal Linux, run `USE_DOCKER=0 ./scripts/build-sm120.sh`.

### 3. Serve on Port `8000` (OpenAI-Compatible API)

```bash
# Default: DFlash2 128K context, PAR=8, FP8 KV (575 Math / 519 Code / 829 c=8 / 17.5K prefill)
./scripts/serve-rtx5090.sh dflash2

# Full 256K context at PAR=8 with DFlash2 (verified 220K needle exact)
./scripts/serve-rtx5090.sh dflash2-256k

# MTP 256K context at PAR=8 (1,034 tok/s c=8 Code, 18.7K prefill)
./scripts/serve-rtx5090.sh mtp

# Peak multi-agent swarm: MTP 128K context at PAR=12 (1,343 tok/s agg Code, 18.7K prefill)
./scripts/serve-rtx5090.sh mtp-128k

# Plain (--no-drafts) 256K context at PAR=8 (181 tok/s c=1, 942 tok/s c=8, 19.1K prefill)
./scripts/serve-rtx5090.sh plain

# Peak BF16 single-stream presets (64K context):
./scripts/serve-rtx5090.sh dflash2-bf16   # 632 tok/s Math, 526 Code, 17.8K prefill
./scripts/serve-rtx5090.sh plain-bf16     # 193 tok/s c=1, 20.4K tok/s prefill
```

Verify health and send a request:

```bash
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4",
    "messages": [{"role": "user", "content": "Write a Python LRU cache."}],
    "max_tokens": 256,
    "temperature": 0.0,
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

### 4. Reproduce Benchmarks & Fidelity Probes

```bash
# c=1 & c=8 decode + 2K/8K/32K cold prefill
python3 scripts/bench_rtx_c1.py /tmp/rtx5090_bench.json 1,8 2048,8192,32768

# 8K & 32K needle retrieval fidelity (expect 20/20 exact, 0.00 typo rate)
python3 scripts/fidelity_probe.py \
  --base http://127.0.0.1:8000/v1 \
  --model qwen4 \
  --depths 8192,32768 \
  --k 20 --trials 4 --temperature 0 --thinking off
```

---

## WSL2 vs. Bare-Metal Linux Notes

All numbers above were measured **inside Windows 11 WSL2 (Ubuntu 24.04)**.

- **Decode speed inside WSL2:** Because `DFlash2`, `MTP`, and `plain` (`DECODE_GRAPH=1`) execute inside **CUDA Graphs**, WSL2 achieves **~93–97% of bare-metal Linux speed** once graphs are captured.
- **VRAM & KV Pool difference:** Windows Desktop (WDDM) reserves `~2.02 GiB` VRAM, leaving `29.41 GiB` free (`5.17–7.56 GiB` FP8 KV pool = `371K–596K` pool tokens). On **bare-metal Linux** (headless or iGPU display), **`+2.0–2.4 GiB`** returns to the KV pool (`7.4–10.0 GiB` = **`535K–775K` pool tokens**), letting you run `DFlash2 256K PAR=8` even at full `CHUNK=4096` or `MTP 256K PAR=12`.
- **WSL2 RAM config:** Add to `C:\Users\<you>\.wslconfig` so the `19.1 GiB` n-gram table fits in page cache:
  ```ini
  [wsl2]
  memory=50GB
  swap=8GB
  ```
- **Windows hardware utilities (e.g. MSI Center / Afterburner / GPU Safeguard+):** Hardware-level PSU protections (such as MSI GPU Safeguard+ per-pin alarm/shutdown) run in PSU firmware regardless of OS, while Windows-only companion software remains active when running via WSL2. On dual-boot native Linux, use **LACT** or `nvidia-smi -pl` for power/clock/fan management.

---

## Grafana & Prometheus Telemetry (Optional)

The `monitoring/` directory includes a ready-to-use **Grafana Alloy** config and `nvidia-smi` GPU metrics collector (`power`, `utilization`, `temperature`, `VRAM`) plus TensorFold's `/metrics` endpoint (`226+` series):

```bash
# 1. Start the 10s GPU textfile collector
mkdir -p /tmp/rtx-textfile
nohup env OUT_DIR=/tmp/rtx-textfile ./monitoring/gpu-metrics-loop.sh >/dev/null 2>&1 &

# 2. Run Grafana Alloy forwarding to your Prometheus remote_write endpoint
docker run -d --name grafana-alloy --restart unless-stopped --network host \
  -e PROMETHEUS_REMOTE_WRITE_URL="http://<your-prometheus-host>:9090/api/v1/write" \
  -e INSTANCE_NAME="rtx-5090" \
  -v "$(pwd)/monitoring/config.alloy:/etc/alloy/config.alloy:ro" \
  -v "/tmp/rtx-textfile:/textfile:ro" \
  grafana/alloy:latest run /etc/alloy/config.alloy
```

---

## License & Attribution

See [LICENSE](LICENSE), [NOTICE](NOTICE), and [VERSIONS.md](VERSIONS.md). Built on top of [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) (`1.3.8`) and the [`qwen4-35b-a3b-dgx-spark`](https://github.com/ursuciprian/qwen4-35b-a3b-dgx-spark) `carbon-v1..v4` patch stack.
