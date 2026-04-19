#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
JOBS="${JOBS:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 8)}"
PYTHON_BIN="${PYTHON:-python}"
BUILD_TYPE="${BUILD_TYPE:-Release}"

if [[ ! -e "$ROOT_DIR/triton-ascend" || ! -e "$ROOT_DIR/AscendNPU-IR" ]]; then
  SKIP_PIP_INSTALL=1 "$ROOT_DIR/scripts/setup-workspace.sh"
fi

if [[ "${BUILD_QEMU:-0}" == "1" ]]; then
  echo "[build] building qemu riscv64-linux-user"
  mkdir -p "$ROOT_DIR/build/qemu"
  (
    cd "$ROOT_DIR/build/qemu"
    "$ROOT_DIR/qemu/configure" \
      --target-list=riscv64-linux-user \
      --prefix="$ROOT_DIR/install/qemu"
    ninja -j "$JOBS"
    ninja install
  )
fi

if [[ "${BUILD_ASCENDNPU_IR:-1}" == "1" ]]; then
  echo "[build] building AscendNPU-IR tools"
  "$ROOT_DIR/AscendNPU-IR/build-tools/build.sh" \
    -o "$ROOT_DIR/build/ascendnpu-ir" \
    --build-type "$BUILD_TYPE" \
    --install-prefix "$ROOT_DIR/install/ascendnpu-ir-pinned" \
    --apply-patches \
    -j "$JOBS" \
    "$@"
fi

echo "[build] installing Triton Ascend in editable mode"
"$PYTHON_BIN" -m pip install -e "$ROOT_DIR/triton-ascend/python"

echo "[build] done"
echo "[build] optional env: export PATH=\"$ROOT_DIR/install/qemu/bin:$ROOT_DIR/install/ascendnpu-ir-pinned/bin:\$PATH\""
