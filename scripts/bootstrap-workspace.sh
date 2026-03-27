#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

clone_if_missing() {
    local url="$1"
    local dst="$2"

    if [[ -d "$ROOT_DIR/$dst/.git" ]]; then
        echo "[skip] $dst already exists"
        return 0
    fi

    git clone "$url" "$ROOT_DIR/$dst"
}

switch_branch_if_repo() {
    local dst="$1"
    local branch="$2"

    if [[ ! -d "$ROOT_DIR/$dst/.git" ]]; then
        return 0
    fi

    if git -C "$ROOT_DIR/$dst" rev-parse --verify "$branch" >/dev/null 2>&1; then
        git -C "$ROOT_DIR/$dst" switch "$branch"
    else
        git -C "$ROOT_DIR/$dst" switch -c "$branch"
    fi
}

clone_if_missing "https://github.com/Ascend/triton-ascend.git" "triton-ascend"
clone_if_missing "https://github.com/Ascend/AscendNPU-IR.git" "AscendNPU-IR"
clone_if_missing "https://github.com/Dao-AILab/flash-attention.git" "flash-attention"

if [[ "${CLONE_QEMU:-1}" == "1" ]]; then
    clone_if_missing "https://gitlab.com/qemu-project/qemu.git" "qemu"
fi

if [[ "${CLONE_LLVM_PROJECT:-0}" == "1" ]]; then
    clone_if_missing "https://github.com/llvm/llvm-project.git" "llvm-project"
fi

switch_branch_if_repo "triton-ascend" "feat/riscv64-rvv-qemu-fa"
switch_branch_if_repo "AscendNPU-IR" "feat/riscv64-rvv-hivm-fa"

mkdir -p "$ROOT_DIR/build" "$ROOT_DIR/install" "$ROOT_DIR/artifacts" "$ROOT_DIR/toolchains"

echo "[ok] workspace bootstrap complete"
