#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON:-python}"

export TRITON_ACTIVE_BACKEND="${TRITON_ACTIVE_BACKEND:-ascend}"
export TRITON_CPU_BACKEND_ARCH="${TRITON_CPU_BACKEND_ARCH:-riscv64-qemu}"

if [[ -d "$ROOT_DIR/install/qemu/bin" ]]; then
  export PATH="$ROOT_DIR/install/qemu/bin:$PATH"
fi
if [[ -d "$ROOT_DIR/install/ascendnpu-ir-pinned/bin" ]]; then
  export PATH="$ROOT_DIR/install/ascendnpu-ir-pinned/bin:$PATH"
fi

echo "[test] vecadd"
"$PYTHON_BIN" "$ROOT_DIR/scripts/run_vecadd_acceptance.py" \
  --artifact-dir "$ROOT_DIR/artifacts/workspace/vecadd" \
  --size "${VECADD_SIZE:-256}" \
  --block-size "${VECADD_BLOCK_SIZE:-64}" \
  --num-blocks "${VECADD_NUM_BLOCKS:-1}" \
  --num-stages "${VECADD_NUM_STAGES:-1}" \
  --print-results

echo "[test] softmax"
"$PYTHON_BIN" "$ROOT_DIR/scripts/run_softmax_acceptance.py" \
  --artifact-dir "$ROOT_DIR/artifacts/workspace/softmax" \
  --rows "${SOFTMAX_ROWS:-4}" \
  --cols "${SOFTMAX_COLS:-8}" \
  --block-size "${SOFTMAX_BLOCK_SIZE:-8}" \
  --print-results

echo "[test] gemm"
"$PYTHON_BIN" "$ROOT_DIR/scripts/run_gemm_acceptance.py" \
  --artifact-dir "$ROOT_DIR/artifacts/workspace/gemm" \
  --m "${GEMM_M:-8}" \
  --n "${GEMM_N:-8}" \
  --k "${GEMM_K:-8}" \
  --block-size-m 1 \
  --block-size-n 1 \
  --block-size-k "${GEMM_BLOCK_SIZE_K:-8}" \
  --print-results

should_run_flash="${RUN_FLASH_ATTN:-auto}"
if [[ "$should_run_flash" == "auto" ]]; then
  if "$PYTHON_BIN" - <<'PY'
import torch
raise SystemExit(0 if torch.cuda.is_available() else 1)
PY
  then
    should_run_flash=1
  else
    should_run_flash=0
  fi
fi

if [[ "$should_run_flash" != "0" ]]; then
  echo "[test] flash attention"
  "$PYTHON_BIN" "$ROOT_DIR/scripts/run_flashattn_forward_acceptance.py" \
    --flash-attn-root "$ROOT_DIR/flash-attention" \
    --artifact-dir "$ROOT_DIR/artifacts/workspace/flash-attention" \
    --print-results
else
  echo "[test] skip flash attention; set RUN_FLASH_ATTN=1 on a CUDA-capable frontend host"
fi

if [[ "${RUN_TUTORIALS:-0}" == "1" ]]; then
  echo "[test] tutorial vector add"
  "$PYTHON_BIN" "$ROOT_DIR/triton-ascend/python/tutorials/01-vector-add.py"
  echo "[test] tutorial softmax"
  "$PYTHON_BIN" "$ROOT_DIR/triton-ascend/python/tutorials/02-fused-softmax.py"
  echo "[test] tutorial gemm"
  "$PYTHON_BIN" "$ROOT_DIR/triton-ascend/python/tutorials/03-matrix-multiplication.py"
  if [[ "$should_run_flash" != "0" ]]; then
    echo "[test] tutorial flash attention"
    "$PYTHON_BIN" "$ROOT_DIR/triton-ascend/python/tutorials/06-fused-attention.py"
  fi
fi

echo "[test] done"
