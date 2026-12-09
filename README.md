# Qwen4-35B-A3B NVFP4 on a Single RTX 5090 (`carbon-v5-rtx`)

High-throughput, OpenAI-compatible inference stack for **Qwen4-35B-A3B NVFP4** on a single **32 GB NVIDIA RTX 5090 (`sm_120a`, 170 SMs, 1,792 GB/s GDDR7)** powered by **TensorFold `carbon-v5-rtx`**—running natively on Linux or inside **Windows 11 WSL2**.

- **Up to `620 tok/s`** single-stream decode (`DFlash2` Math `T=0`; **`524 tok/s`** Code `T=0`, **`453 tok/s`** Code `T=1.0`)
- **Up to `1,205 tok/s` aggregate** across 12 concurrent streams (`MTP`, `PAR=12`, `103 tok/s` per stream)
- **`177 tok/s` plain decode (`--no-drafts`)** via single-GPU CUDA Graph capture (**`+89%`** over `carbon-v4`)
- **Up to `16,322 tok/s` cold prefill** (`32K` prompt in `2.2–2.5 s`) via 256-CTA GDN prefill + fused `fn_gdn_norm_q8`
- **Verified `20/20` exact retrieval fidelity** (`0.00` typo rate) at both **8K (15,308 tok)** and **32K (60,016 tok)** context (`T=0`)
- **Fits `65,536` context + 8–12 parallel streams** inside `~23 GiB` VRAM (`DENSE_Q8=4`, `KV_PAGES=1024`)

---

## Performance Summary (Single RTX 5090 32 GB, WSL2)

| Serving Mode | Best For | `c=1` Math `T=0` | `c=1` Code `T=0` | `c=1` Prose `T=0` | Peak Multi-Stream (`T=0`) | Cold Prefill (`32K`) | VRAM (`CTX=65536`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`dflash2`** (`PAR=8`) | Fastest single-user coding / math / agents | **620.3 tok/s** *(589.1 `bench_rtx_c1`)* | **524.4 tok/s** | 249.6–259.3 tok/s | 779.3 tok/s (`c=8`) | 14,861 tok/s | 23.27 GiB |
| **`mtp`** (`PAR=12`) | Highest aggregate throughput / multi-agent swarms | 335.6 tok/s | 302.9 tok/s | **263.9 tok/s** | **1,204.7 tok/s** (`c=12`) | 15,479 tok/s | 22.84 GiB |
| **`plain`** (`--no-drafts`, `PAR=4`) | Fastest prefill & rock-solid flat latency | 176.1 tok/s | 177.0 tok/s | 177.0 tok/s | 590.7 tok/s (`c=4`) | **16,322 tok/s** | 23.49 GiB |

Full benchmark tables, per-stage CUDA-event breakdowns, and `8K`/`32K` fidelity logs: **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**

---

## What `carbon-v5-rtx` Optimizes for RTX 5090 (`sm_120a`)

TensorFold `carbon-v4` was tuned heavily for NVIDIA DGX Spark (`sm_121a`, 48 SMs, 273 GB/s). Profiling `carbon-v4` on a 170-SM / 1,792 GB/s RTX 5090 revealed three major bottlenecks that `carbon-v5-rtx` fixes cleanly (`8` files, `+123/-15` lines, all guarded by `sms >= 80` so GB10 behavior is untouched):

1. **256-CTA GDN Prefill + Fused `fn_gdn_norm_q8` (`-25.4%` GDN stage time, `+8.5%` to `+14.9%` prefill):** `fn_gdn_fused` launched only 32 CTAs (`NV=32` value heads), leaving 81% of the RTX 5090's 170 SMs idle during prefill. On `sms >= 80`, non-mark prefill switches to 256-CTA `fn_gdn_rows` paired with a new `fn_gdn_norm_q8` kernel that emits MXFP8 `(aq, as)` directly for `out_proj`.
2. **Single-GPU `round_graph` for `plain` (`--no-drafts`, `+89%` decode):** Enables `TF_FLASHNEXT_DECODE_GRAPH=1` on single-GPU (`e.collective == null`) using sequence generation IDs and paged-KV page-count keys, jumping `plain` `c=1` from `93.8 tok/s` to **`177.0 tok/s`**.
3. **High-SM Auto-Tuning (`+19%` to `+25%` vs unpatched defaults):** Automatically disables the 33/64-CTA `HC_Q8_FUSE` kernel on `>= 80` SMs in favor of `qmmf`'s 4-stage `cp.async` + Thread Block Cluster DSMEM path, and auto-scales `qmmf` `half_below` to `3 × sms` (`510` on RTX 5090).

Details & negative A/B experiments documented in **[patches/README.md](patches/README.md)**.

---

## Prerequisites

- **GPU:** NVIDIA RTX 5090 32 GB (`sm_120a`) — Driver `570+` (`CUDA 12.8+` / `13.x` recommended)
- **System RAM:** **48+ GB** recommended (`61+ GB` ideal) so the `19.1 GiB` n-gram/PLE table stays warm in Linux page cache (`--ram` / `TF_FLASHNEXT_TABLE_WARM=1`). On WSL2, ensure `.wslconfig` grants at least `48GB` memory.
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

This downloads Zig `0.17.0`, clones upstream TensorFold (`ashhart/TensorFold` @ `c05d9ff3`), applies the full `qwen4-base` -> `carbon-v1..v4` -> `carbon-v5-rtx` patch stack, and compiles `.build-rtx5090/tensorfold/zig-out-sm120/native/bin/tensorfold-native` (`~158 MB`, links only `libc.so.6`).

> **Tip:** If you already have CUDA `13.2+` `nvcc` installed locally on bare-metal Linux, run `USE_DOCKER=0 ./scripts/build-sm120.sh`.

### 3. Serve on Port `8000` (OpenAI-Compatible API)

```bash
# Fastest single-stream (DFlash2, PAR=8, CTX=65536 — up to 620 tok/s)
./scripts/serve-rtx5090.sh dflash2

# Highest multi-stream throughput (MTP, PAR=12, CTX=65536 — up to 1,205 tok/s agg)
./scripts/serve-rtx5090.sh mtp

# Fastest prefill & flat no-spec decode (plain, PAR=4, CTX=65536 — 177 tok/s c=1, 16.3K tok/s prefill)
./scripts/serve-rtx5090.sh plain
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
# c=1 decode + 2K/8K/32K cold prefill
python3 scripts/bench_rtx_c1.py /tmp/rtx5090_c1.json

# 8K & 32K needle retrieval fidelity (expect 20/20 exact, 0.00 typo rate)
python3 scripts/fidelity_probe.py \
  --base http://127.0.0.1:8000/v1 \
  --model qwen4 \
  --depths 8192,32768 \
  --k 20 --trials 1 --temperature 0 --thinking off
```

---

## WSL2 vs. Bare-Metal Linux Notes

All numbers above were measured **inside Windows 11 WSL2 (Ubuntu 24.04)**.

- **Decode speed inside WSL2:** Because `DFlash2`, `MTP`, and `plain` (`DECODE_GRAPH=1`) all execute inside **CUDA Graphs**, WSL2 achieves **~95–99% of bare-metal Linux speed** once graphs are captured.
- **VRAM difference:** Windows Desktop (WDDM) reserves `~2.2 GiB` VRAM, leaving `~30.0 GiB` usable (`PAR=8` DFlash2 or `PAR=12` MTP at `CTX=65536`). On **bare-metal Linux**, all `~32.0 GiB` is available—letting you raise `PAR` (e.g. `PAR=10–12` DFlash2 or `PAR=16` MTP) or run `TF_FLASHNEXT_CHUNK_SOLO=8192` with `DFlash2`.
- **WSL2 RAM config:** Add to `C:\Users\<you>\.wslconfig` so the `19.1 GiB` n-gram table fits in page cache:
  ```ini
  [wsl2]
  memory=50GB
  swap=8GB
  ```
- **Windows hardware utilities (e.g. MSI Center / Afterburner / GPU Safeguard+):** Hardware-level PSU protections (such as MSI GPU Safeguard+ per-pin alarm/shutdown) run in PSU firmware regardless of OS, while Windows-only companion software (automatic 75% GPU throttle interlocks, GUI overlays) remains active when running via WSL2. On dual-boot native Linux, use **LACT** or `nvidia-smi -pl` for power/clock/fan management.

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
