# RTX 5090 Benchmarks & Bottleneck Analysis (`carbon-v6-rtx`)

All benchmarks were measured on a single **ASUS TUF Gaming NVIDIA GeForce RTX 5090 (32 GB GDDR7, `sm_120a`, 170 SMs, 1,792 GB/s)** paired with an **AMD Ryzen 9 9950X3D (16C/32T)** and **61 GB system RAM** running **WSL2 Ubuntu 24.04** (Windows Driver `621.47`, CUDA `13.5` runtime, built with `nvcc 13.2.86` + Zig `0.17.0`).

- **Checkpoint:** [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) (`7d83fac3c8f038eebf69d6373e332853fb5001a7`)
- **DFlash2 Drafter:** [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`)
- **Context / KV Pool (`carbon-v6-rtx`):** **`131,072` (128K) – `262,144` (256K) context at `PAR=8–12`** inside WSL2 (`~29.4 GiB` free VRAM) via unified `engine_paged` + **FP8 E4M3 paged KV (`14.61 KiB/tok` DFlash2/MTP, `13.28 KiB/tok` plain; BF16 indexer keys)**. Bare-metal Linux adds **`+2.0–2.4 GiB`** extra KV pool (`~530K–780K` pool tokens).
- **Peak GPU Power:** `473.6 W` (`99%` util, `52.5 °C`) via live Grafana Alloy telemetry.
- **Raw CSV:** [docs/data/bench.csv](data/bench.csv)

---

## 1. Headline Throughput (`carbon-v6-rtx`)

### Large-Context `PAR >= 8` Modes (`TF_FLASHNEXT_KV8=1`, `TF_FLASHNEXT_KV_PAGES=512`, `thinking = off`)

| Mode (`CTX`, `PAR`) | KV Pool (WSL2) | `c=1` Math `T=0` | `c=1` Code `T=0` | `c=1` Prose `T=0` | Multi-Stream (`T=0`) | Cold Prefill (`32K`) |
|---|---|---:|---:|---:|---:|---:|
| **`dflash2`** (`128K`, `PAR=8`, `CHUNK=4096`) | `5.17 GiB` (`371K` tok) | **575.2 tok/s** | **519.1 tok/s** | 252.1 tok/s | **829.4 tok/s** (`c=8`, `126.9`/req) | **17,496 tok/s** (`1.88 s`) |
| **`dflash2-256k`** (`256K`, `PAR=8`, `CHUNK=2048`) | `6.23 GiB` (`447K` tok) | 517.6 tok/s | 452.1 tok/s | 234.4 tok/s | 744.1 tok/s (`c=8`, `114.6`/req) | 12,769 tok/s (`2.58 s`) |
| **`mtp`** (`256K`, `PAR=8`, `CHUNK=4096`) | `6.36 GiB` (`457K` tok) | 341.0 tok/s | 335.7 tok/s | **268.0 tok/s** | **1,033.6 tok/s** (`c=8`, `143.3`/req) | **18,696 tok/s** (`1.76 s`) |
| **`mtp-128k`** (`128K`, `PAR=12`, `CHUNK=4096`) | `6.40 GiB` (`459K` tok) | 354.4 tok/s | — | — | **1,343.3 tok/s** (`c=12`, `121.5`/req) | **18,665 tok/s** (`1.77 s`) |
| **`plain`** (`256K`, `PAR=8`, `CHUNK=4096`) | `7.56 GiB` (`596K` tok) | 175.9 tok/s | 180.6 tok/s | 179.5 tok/s | **941.7 tok/s** (`c=8`, `121.1`/req) | **19,065 tok/s** (`1.73 s`) |

### Peak BF16 Single-Stream & Raw Prefill Modes (`CTX=65536`, `KV8=0`)

| Mode (`CTX`, `PAR`) | `c=1` Math `T=0` | `c=1` Code `T=0` | `c=1` Code `T=1.0` | `c=1` Prose `T=0` / `T=1.0` | Cold Prefill (`32K`) |
|---|---:|---:|---:|---:|---:|
| **`dflash2-bf16`** (`64K`, `PAR=8`, `CHUNK=4096`) | **632.3 tok/s** | **526.4 tok/s** | **521.9 tok/s** | **262.5 / 265.3 tok/s** | **17,798 tok/s** (`1.852 s`) |
| **`plain-bf16`** (`64K`, `PAR=4`, `CHUNK=8192`) | 191.0 tok/s | **193.0 tok/s** | 192.7 tok/s | **193.0 / 192.0 tok/s** | **20,408 tok/s** (`1.617 s`) |

---

## 2. Long-Context & Concurrent Retrieval Fidelity (`T = 0`, `thinking = off`)

Verified on `carbon-v6-rtx` with **BF16 WY GDN + FP8 E4M3 Paged KV (`TF_FLASHNEXT_KV8=1`)**:

| Test | Mode (`CTX`, `PAR`) | Actual Prompt Tokens | Result | Typo Rate | Wall / TTFT | Effective Prefill |
|---|---|---:|---|---:|---:|---:|
| `fidelity_probe` (`8K` × 4 trials) | `dflash2` (`128K`, `PAR=8`) | `15,205` | **20 / 20 exact** | **0.00** | `0.91 s` TTFT | `16.7K tok/s` |
| `fidelity_probe` (`32K` × 4 trials) | `dflash2` (`128K`, `PAR=8`) | `59,990` | **20 / 20 exact** | **0.00** | `3.55 s` TTFT | `16.9K tok/s` |
| **`c=8` Concurrent Long-Context Stress** | `dflash2` (`128K`, `PAR=8`) | **`177,177` in-flight** (`8 × 22,147`) | **8 / 8 exact** | **0.00** | `13.36 s` wall | `13,261 tok/s` |
| `115K` Single-Stream Needle | `dflash2` (`128K`, `PAR=8`) | `115,776` | **Exact match** | **0.00** | `8.35 s` wall | `13,866 tok/s` |
| **`220K` Single-Stream Needle** | `dflash2-256k` (`256K`, `PAR=8`) | **`220,976`** | **Exact match** | **0.00** | `18.71 s` wall | `11,813 tok/s` |

---

## 3. Progression: `carbon-v4` → `carbon-v5-rtx` → `carbon-v6-rtx`

| Workload | `carbon-v4` Default | `carbon-v5-rtx` (`64K` BF16) | **`carbon-v6-rtx` (`128K–256K` FP8 KV / `64K` BF16)** | Total Gain vs `v4` |
|---|---:|---:|---:|---:|
| `plain` `c=1` (`--no-drafts`) | 93.8 tok/s | 177.0 tok/s | **193.0 tok/s** BF16 (`180.6` @ `256K` KV8) | **`+105.8%`** |
| `DFlash2` `c=1` Math `T=0` | ~460 tok/s | 589.1 tok/s | **632.3 tok/s** BF16 (`575.2` @ `128K` KV8) | **`+37.5%`** |
| `DFlash2` `c=8` Aggregate Code `T=0` | ~650 tok/s | 779.3 tok/s (`64K`) | **829.4 tok/s** (`128K` KV8!) | **`+27.6%`** |
| `MTP` `c=12` Aggregate Code `T=0` | ~960 tok/s | 1,204.7 tok/s (`64K`) | **1,343.3 tok/s** (`128K` KV8!) | **`+39.9%`** |
| `DFlash2` `32K` Cold Prefill | 13,277 tok/s | 14,861 tok/s | **17,798 tok/s** BF16 (`17,496` @ `128K` KV8) | **`+34.0%`** |
| `MTP` `32K` Cold Prefill | 14,065 tok/s | 15,479 tok/s | **18,696 tok/s** (`256K` KV8!) | **`+32.9%`** |
| `plain` `32K` Cold Prefill | 15,049 tok/s | 16,322 tok/s | **20,408 tok/s** BF16 (`19,065` @ `256K` KV8) | **`+35.6%`** |
| Max Context at `PAR=8` (WSL2 32 GB) | `64K` | `64K` | **`256K`** (`DFlash2`, `MTP`, `plain`) | **`4× context`** |

---

## 4. WSL2 vs. Bare-Metal Linux KV Pool Headroom (`TF_FLASHNEXT_KV8=1`)

On Windows 11 + WSL2, WDDM/DWM reserves `~2.02 GiB` (`2,067 MiB`) before TensorFold starts (`29.41 GiB` free of `31.84 GiB`). On headless bare-metal Linux (or using the CPU iGPU for display), **`+2.0–2.4 GiB`** returns directly to the paged KV pool:

| Mode | WSL2 KV Pool (Measured) | Bare-Metal Linux KV Pool (Est.) | Additional Capability on Native Linux |
|---|---:|---:|---|
| `dflash2` (`CHUNK=4096`, `PAR=8`) | `5.17 GiB` (`371K` pool tok) | **`~7.4–7.6 GiB`** (`~535K` pool tok) | Runs **`256K` `PAR=8` at full `CHUNK=4096`** (or `128K` `PAR=12`) |
| `dflash2-256k` (`CHUNK=2048`, `PAR=8`) | `6.23 GiB` (`447K` pool tok) | **`~8.4–8.6 GiB`** (`~605K` pool tok) | **2 full `256K` windows** simultaneously |
| `mtp` (`CHUNK=4096`, `PAR=8`/`12`) | `6.36 GiB` (`457K` pool tok) | **`~8.5–8.7 GiB`** (`~610K` pool tok) | Unlocks **`MTP 256K PAR=12`** |
| `plain` (`CHUNK=4096`, `PAR=8`) | `7.56 GiB` (`596K` pool tok) | **`~9.8–10.0 GiB`** (`~775K` pool tok) | **~3 full `256K` windows** simultaneously |
