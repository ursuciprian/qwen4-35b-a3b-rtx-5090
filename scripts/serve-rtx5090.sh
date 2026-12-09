#!/usr/bin/env bash
# Serve Qwen4-35B-A3B NVFP4 on a single NVIDIA RTX 5090 (32 GB GDDR7, sm_120a)
# using TensorFold carbon-v5-rtx (native Linux or WSL2 Ubuntu 24.04).
#
# Usage:
#   MODEL_DIR=/path/to/Qwen4-35B-A3B-NVFP4 \
#   DFLASH2_DIR=/path/to/Qwen4-35B-A3B-Dflash2 \
#   ./scripts/serve-rtx5090.sh [dflash2|mtp|plain] [extra tensorfold flags...]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${BIN:-$REPO_ROOT/.build-rtx5090/tensorfold/zig-out-sm120/native/bin/tensorfold-native}"
HF_HUB="${HF_HUB:-$HOME/.cache/huggingface/hub}"

resolve_snapshot() {
  local repo_dir="$1"
  local snap_root="$HF_HUB/models--${repo_dir//\//--}/snapshots"
  if [[ -d "$snap_root" ]]; then
    ls -1dt "$snap_root"/* 2>/dev/null | head -n 1 || true
  fi
}

SRC="${MODEL_DIR:-$(resolve_snapshot RadixArk/Qwen4-35B-A3B-NVFP4)}"
DFLASH2="${DFLASH2_DIR:-$(resolve_snapshot RadixArk/Qwen4-35B-A3B-Dflash2)}"

if [[ ! -x "$BIN" ]]; then
  echo "ERROR: tensorfold-native binary not found at $BIN" >&2
  echo "       Run ./scripts/build-sm120.sh first, or set BIN=/path/to/tensorfold-native" >&2
  exit 1
fi
if [[ -z "$SRC" || ! -d "$SRC" ]]; then
  echo "ERROR: Qwen4-35B-A3B-NVFP4 checkpoint not found. Download with:" >&2
  echo "       hf download RadixArk/Qwen4-35B-A3B-NVFP4" >&2
  echo "       or set MODEL_DIR=/path/to/snapshot" >&2
  exit 1
fi

# Overlay tokenizer-compat if present (RadixArk Qwen4 tokenizer compatibility)
MODEL="${MODEL_STAGE_DIR:-/tmp/qwen4-serve}"
rm -rf "$MODEL" && mkdir -p "$MODEL"
for f in "$SRC"/*; do ln -sfn "$f" "$MODEL/"; done
if [[ -d "$SRC/tokenizer-compat" ]]; then
  for f in "$SRC"/tokenizer-compat/*; do ln -sfn "$f" "$MODEL/"; done
  rm -f "$MODEL/tokenizer-compat"
fi

MODE="${1:-dflash2}"
shift || true

# On WSL2, ensure /usr/lib/wsl/lib is ahead on LD_LIBRARY_PATH for libcuda.so.1
if [[ -d /usr/lib/wsl/lib ]]; then
  export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
fi

# Verified carbon-v5-rtx defaults for RTX 5090 (32 GB GDDR7, 170 SMs)
# Note: carbon-v5-rtx automatically selects 256-CTA GDN prefill + fn_gdn_norm_q8,
# disables low-CTA HC_Q8_FUSE on >= 80 SMs, and scales qmmf half_below to 3*sms.
export TF_FLASHNEXT_TABLE_WARM=1
export TF_FLASHNEXT_GATHER_EARLY=1
export TF_FLASHNEXT_ATTN_LANES=1
export TF_FLASHNEXT_ATTN_LANES_PAGED=1
export TF_FLASHNEXT_GDN_LANES32="${TF_FLASHNEXT_GDN_LANES32:-1}"
export TF_FLASHNEXT_DEVICE_DRAW=1
export TF_FLASHNEXT_KV_PAGES="${TF_FLASHNEXT_KV_PAGES:-1024}"
export TF_FLASHNEXT_DENSE_Q8="${TF_FLASHNEXT_DENSE_Q8:-4}"
export TF_FLASHNEXT_DENSE_Q8_DRAFT="${TF_FLASHNEXT_DENSE_Q8_DRAFT:-1}"
export TF_FLASHNEXT_HEAD2=1
export TF_FLASHNEXT_HEAD2_KEEP=256
export TF_FLASHNEXT_HEAD2_COMPACT=1
export TF_FLASHNEXT_MXFP8_TC=1
export TF_FLASHNEXT_MOE_FP4_TC=1
export TF_FLASHNEXT_PROMPT_EXPERT_TILE=2
export TF_FLASHNEXT_QSA_TC=1
export TF_FLASHNEXT_ROUTER_FAST=1
export TF_FLASHNEXT_MOE_PDL="${TF_FLASHNEXT_MOE_PDL:-0}"
export TF_FLASHNEXT_ATTN_PIPE=0
export TF_FLASHNEXT_PREFILL_MTP_LEAN=1
export TF_FLASHNEXT_WINDOW_GRAPH_PARITY="${TF_FLASHNEXT_WINDOW_GRAPH_PARITY:-1}"
export TF_FLASHNEXT_GRAPH_TAIL="${TF_FLASHNEXT_GRAPH_TAIL:-1}"
export TF_QMMF_HALF_BN="${TF_QMMF_HALF_BN:-1}"
export TF_FLASHNEXT_MTP_MAX_LANES=32

case "$MODE" in
  dflash2)
    if [[ -z "$DFLASH2" || ! -d "$DFLASH2" ]]; then
      echo "ERROR: DFlash2 drafter not found. Download with:" >&2
      echo "       hf download RadixArk/Qwen4-35B-A3B-Dflash2" >&2
      echo "       or set DFLASH2_DIR=/path/to/snapshot" >&2
      exit 1
    fi
    export TF_DFLASH_GRAPH=1
    export TF_Q35_DFLASH_ABSORB_BATCH=1
    export TF_FLASHNEXT_CHUNK_SOLO="${TF_FLASHNEXT_CHUNK_SOLO:-4096}"
    PAR_DEF=8
    EXTRA_ARGS=(--drafter "$DFLASH2")
    ;;
  mtp)
    export TF_FLASHNEXT_CHUNK_SOLO="${TF_FLASHNEXT_CHUNK_SOLO:-4096}"
    PAR_DEF=12
    EXTRA_ARGS=()
    ;;
  plain)
    export TF_FLASHNEXT_DECODE_GRAPH="${TF_FLASHNEXT_DECODE_GRAPH:-1}"
    export TF_FLASHNEXT_CHUNK_SOLO="${TF_FLASHNEXT_CHUNK_SOLO:-8192}"
    PAR_DEF=4
    EXTRA_ARGS=(--no-drafts)
    ;;
  *)
    echo "Unknown mode: $MODE (use dflash2 | mtp | plain)" >&2
    exit 1
    ;;
esac

ARGS=(serve "$MODEL"
  --host "${HOST:-0.0.0.0}"
  --port "${PORT:-8000}"
  --name "${SERVED_NAME:-qwen4-35b-a3b}"
  --alias RadixArk/Qwen4-35B-A3B-NVFP4
  --alias qwen4
  --context "${CTX:-65536}"
  --prompt-cache-gib "${PCACHE:-0}"
  --parallel "${PAR:-$PAR_DEF}"
  "${EXTRA_ARGS[@]}"
)

exec "$BIN" "${ARGS[@]}" "$@"
