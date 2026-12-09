#!/usr/bin/env bash
# Build TensorFold carbon-v6-rtx natively for RTX 5090 (x86_64 sm_120a, Qwen4-35B-A3B).
# Uses an NVIDIA CUDA 13.2+ container (default: nvidia/cuda:13.2.0-devel-ubuntu24.04)
# or a local nvcc if USE_DOCKER=0.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_DIR="${WORK_DIR:-$REPO_ROOT/.build-rtx5090}"
TF_REPO="${TF_REPO:-https://github.com/ashhart/TensorFold.git}"
TF_REF="${TF_REF:-c05d9ff3b879b94d2c7c0d35967b5b1536eeb7e0}"
ZIG_VER="${ZIG_VER:-0.17.0}"
CUDA_IMAGE="${CUDA_IMAGE:-nvidia/cuda:13.2.0-devel-ubuntu24.04}"
USE_DOCKER="${USE_DOCKER:-1}"
JOBS="${JOBS:-$(nproc)}"

mkdir -p "$WORK_DIR"

# 1. Fetch Zig 0.17.0 (x86_64) if not already present
ZIG_DIR="$WORK_DIR/zig-x86_64-linux-${ZIG_VER}"
if [[ ! -x "$ZIG_DIR/zig" ]]; then
  echo "==> Downloading Zig ${ZIG_VER} (x86_64-linux)..."
  curl -fL "https://ziglang.org/download/${ZIG_VER}/zig-x86_64-linux-${ZIG_VER}.tar.xz" \
    | tar -xJ -C "$WORK_DIR"
fi

# 2. Clone upstream TensorFold and apply patch stack (qwen4-base -> carbon-v1..v4 -> carbon-v5-rtx -> carbon-v6-rtx)
TF_SRC="$WORK_DIR/tensorfold"
if [[ ! -d "$TF_SRC/.git" ]]; then
  echo "==> Cloning TensorFold (${TF_REF})..."
  git clone "$TF_REPO" "$TF_SRC"
  cd "$TF_SRC"
  git checkout -b carbon-v6-rtx "$TF_REF"

  apply_dir() {
    local d="$1"
    for p in "$d"/*.patch; do
      [[ -e "$p" ]] || continue
      echo "    Applying $(basename "$d")/$(basename "$p")..."
      git apply --3way "$p" || git apply "$p"
    done
  }

  apply_dir "$REPO_ROOT/patches/qwen4-base"
  apply_dir "$REPO_ROOT/patches/carbon-v1"
  apply_dir "$REPO_ROOT/patches/carbon-v2"
  apply_dir "$REPO_ROOT/patches/carbon-v3"
  apply_dir "$REPO_ROOT/patches/carbon-v4"
  apply_dir "$REPO_ROOT/patches/carbon-v5-rtx"
  apply_dir "$REPO_ROOT/patches/carbon-v6-rtx"

  git add -A
  git -c user.name="builder" -c user.email="builder@local" commit -m "Apply carbon-v6-rtx stack"
fi

# 3. Compile tensorfold-native for sm_120a (Qwen4-35B-A3B shape)
BUILD_CMD='
  export PATH="$ZIG_BIN:/usr/local/cuda/bin:$PATH"
  zig build native \
    -j'"$JOBS"' \
    -Doptimize=fast \
    -Dnvcc=/usr/local/cuda/bin/nvcc \
    -Dsm=120 \
    -Dnative-fp-decode=true \
    -Dflashnext-shape=a3b \
    -p zig-out-sm120
'

echo "==> Building tensorfold-native (sm_120a, ReleaseFast, -j${JOBS})..."
if [[ "$USE_DOCKER" == "1" ]]; then
  docker run --rm --entrypoint bash \
    -v "$WORK_DIR:/work" \
    -w /work/tensorfold \
    -e "ZIG_BIN=/work/zig-x86_64-linux-${ZIG_VER}" \
    "$CUDA_IMAGE" -c "$BUILD_CMD"
else
  cd "$TF_SRC"
  ZIG_BIN="$ZIG_DIR" bash -c "$BUILD_CMD"
fi

OUT_BIN="$TF_SRC/zig-out-sm120/native/bin/tensorfold-native"
ls -lh "$OUT_BIN"
echo "==> Done! Binary ready at: $OUT_BIN"
