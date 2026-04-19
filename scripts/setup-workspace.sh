#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
JOBS="${JOBS:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 8)}"
PYTHON_BIN="${PYTHON:-python}"

submodules=(
  thirdparty/triton-ascend
  thirdparty/AscendNPU-IR
  thirdparty/flash-attention
)

if [[ "${INIT_HEAVY_SUBMODULES:-1}" != "0" ]]; then
  submodules+=(
    thirdparty/qemu
    thirdparty/llvm-project
  )
fi

echo "[setup] syncing submodule metadata"
git -C "$ROOT_DIR" submodule sync --recursive

echo "[setup] updating submodules: ${submodules[*]}"
git -C "$ROOT_DIR" submodule update --init --recursive --jobs "$JOBS" "${submodules[@]}"

link_if_missing() {
  local src="$1"
  local dst="$2"

  if [[ -L "$dst" ]]; then
    return 0
  fi
  if [[ -e "$dst" ]]; then
    echo "[setup] keep existing $dst"
    return 0
  fi
  ln -s "$src" "$dst"
  echo "[setup] linked $dst -> $src"
}

link_if_missing "thirdparty/triton-ascend" "$ROOT_DIR/triton-ascend"
link_if_missing "thirdparty/AscendNPU-IR" "$ROOT_DIR/AscendNPU-IR"
link_if_missing "thirdparty/flash-attention" "$ROOT_DIR/flash-attention"
if [[ -e "$ROOT_DIR/thirdparty/qemu" ]]; then
  link_if_missing "thirdparty/qemu" "$ROOT_DIR/qemu"
fi
if [[ -e "$ROOT_DIR/thirdparty/llvm-project" ]]; then
  link_if_missing "thirdparty/llvm-project" "$ROOT_DIR/llvm-project"
fi

mkdir -p "$ROOT_DIR/build" "$ROOT_DIR/install" "$ROOT_DIR/artifacts" "$ROOT_DIR/toolchains"

if [[ "${SKIP_PIP_INSTALL:-0}" != "1" ]]; then
  echo "[setup] installing Triton Ascend in editable mode"
  "$PYTHON_BIN" -m pip install -e "$ROOT_DIR/triton-ascend/python"
fi

echo "[setup] workspace ready"
echo "[setup] next: ./scripts/build-workspace.sh"
