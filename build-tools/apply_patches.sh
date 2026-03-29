#!/bin/bash
# This script is used to apply or clean-up patches to submodules.
#
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

set -e

GIT_ROOT=$(git rev-parse --show-toplevel 2>/dev/null)
THIRD_PARTY_FOLDER=$GIT_ROOT/third-party
readonly PATCH_FOLDER=$GIT_ROOT/build-tools/patches
readonly PREPARE_LLVM20_SCRIPT=$GIT_ROOT/build-tools/prepare_llvm20_source.sh
readonly OPTION="${1:-}"

# will be inside third-party folder with basename as the submodule folder name
readonly SUBMODULES=(
  "torch-mlir"
  "llvm-project"
)

readonly SUBMODULE_INCLUDES=(
  ""
  "--include=mlir/* --include=llvm/*"
)

LLVM_PATCH_ROOT=""

usage_and_exit() {
  echo "Usage:"
  echo "  apply_patches.sh [--clean-up]"
  echo "     --clean-up  Reset the applied patches. This will also reset changes you made to the submodule."
  exit 1
}

llvm_patch_already_present() {
  local patch_name
  patch_name="$(basename "$1")"
  local llvm_root="${2:-$THIRD_PARTY_FOLDER/llvm-project}"
  case "$patch_name" in
    0002-*)
      grep -q 'onDemandBarePtrCallConv = false;' \
        "$llvm_root/mlir/include/mlir/Conversion/LLVMCommon/LoweringOptions.h" && \
      grep -q 'inputArgumentsShouldUseBarePtrCallConv' \
        "$llvm_root/mlir/lib/Conversion/FuncToLLVM/FuncToLLVM.cpp"
      ;;
    0015-*)
      grep -q 'isProducerConsumedImpl' \
        "$llvm_root/mlir/lib/Dialect/SCF/TransformOps/SCFTransformOps.cpp" && \
      grep -q 'adjustProducerLoopUsers' \
        "$llvm_root/mlir/lib/Dialect/SCF/Utils/Utils.cpp"
      ;;
    0022-*)
      grep -q 'for (func::ReturnOp returnOp : getReturnOps(funcOp))' \
        "$llvm_root/mlir/lib/Dialect/Bufferization/Transforms/FuncBufferizableOpInterfaceImpl.cpp" && \
      grep -q 'call_to_unknown_tensor_returning_func' \
        "$llvm_root/mlir/test/Dialect/Bufferization/Transforms/one-shot-module-bufferize.mlir"
      ;;
    0026-*)
      grep -q 'OpFoldResult newLength = min(sub(srcSize, newOffset), sub(length, newLow));' \
        "$llvm_root/mlir/lib/Dialect/Tensor/IR/TensorTilingInterfaceImpl.cpp"
      ;;
    0031-*)
      grep -q 'LogicalResult getIterationDomainTileFromResultTile(' \
        "$llvm_root/mlir/lib/Dialect/Tensor/IR/TensorTilingInterfaceImpl.cpp" && \
      grep -q 'fuse_static_pad_tensor_3_4' \
        "$llvm_root/mlir/test/Dialect/Tensor/tiling.mlir"
      ;;
    0040-*)
      grep -q 'bool foldRankReducingSlices = true;' \
        "$llvm_root/mlir/include/mlir/Dialect/Linalg/Transforms/Transforms.h" && \
      grep -q 'struct BubbleUpExtractSliceOptions' \
        "$llvm_root/mlir/include/mlir/Dialect/Linalg/Transforms/Transforms.h" && \
      grep -q 'bool isOffsetBytesAligned(ExtractSliceOp op, int64_t bytesToAlign);' \
        "$llvm_root/mlir/include/mlir/Dialect/Tensor/Utils/Utils.h" && \
      grep -q 'bool mlir::tensor::isOffsetBytesAligned' \
        "$llvm_root/mlir/lib/Dialect/Tensor/Utils/Utils.cpp"
      ;;
    0044-*|0045-*|0046-*|0047-*|0048-*)
      grep -Fq 'if (srcShape[idx - 1] == 1)' \
        "$llvm_root/mlir/lib/Dialect/MemRef/IR/MemRefOps.cpp" && \
      grep -Fq 'memref<1x1x1024xi8, strided<[40960, 4096, 1], offset: 0>>' \
        "$llvm_root/mlir/test/Dialect/MemRef/ops.mlir" && \
      grep -Fq 'memref<24x1x1x1024xi8, strided<[40960, 40960, 4096, 1], offset: 0>>' \
        "$llvm_root/mlir/test/Dialect/MemRef/ops.mlir"
      ;;
    *)
      return 1
      ;;
  esac
}

resolve_patch_target_dir() {
  local folder_name="$1"
  local patch_target=""

  if [[ "$folder_name" != "llvm-project" ]]; then
    printf '%s\n' "$THIRD_PARTY_FOLDER/$folder_name"
    return 0
  fi

  if [[ -n "$LLVM_PATCH_ROOT" ]]; then
    printf '%s\n' "$LLVM_PATCH_ROOT"
    return 0
  fi

  if [[ -x "$PREPARE_LLVM20_SCRIPT" ]]; then
    if patch_target="$("$PREPARE_LLVM20_SCRIPT" 2>/dev/null)" && [[ -d "$patch_target/.git" ]]; then
      LLVM_PATCH_ROOT="$patch_target"
      printf '%s\n' "$LLVM_PATCH_ROOT"
      return 0
    fi
  fi

  LLVM_PATCH_ROOT="$THIRD_PARTY_FOLDER/llvm-project"
  printf '%s\n' "$LLVM_PATCH_ROOT"
}

apply_single_patch() {
  local patch_file="$1"
  local patch_target="$2"
  if [[ ! -s "$patch_file" ]]; then
    echo "Skipping empty LLVM patch: $(basename "$patch_file")"
    return 0
  fi
  if git apply --check "$patch_file" >/dev/null 2>&1; then
    git apply "$patch_file"
    return 0
  fi
  if git apply --reverse --check "$patch_file" >/dev/null 2>&1; then
    echo "Skipping reverse-applicable LLVM patch: $(basename "$patch_file")"
    return 0
  fi
  if llvm_patch_already_present "$patch_file" "$patch_target"; then
    echo "Skipping already-present LLVM patch: $(basename "$patch_file")"
    return 0
  fi
  ${PATCH_CMD:-patch} -p1 --merge < "$patch_file"
}

apply_patches() {
  echo "Applying patches to submodules"
  cd $THIRD_PARTY_FOLDER
  for (( i=0; i<${#SUBMODULES[@]}; i++ )); do
    # get folder name
    folder_name=${SUBMODULES[i]}
    if [[ "$folder_name" == "torch-mlir" && "${BISHENGIR_SKIP_TORCH_MLIR_PATCHES:-0}" == "1" ]]; then
      echo "Skipping patches for torch-mlir"
      continue
    fi
    patch_target="$(resolve_patch_target_dir "$folder_name")"
    cd "$patch_target"
    echo "Applying patches for $submodule_url"
    for patch_file in $PATCH_FOLDER/$folder_name/*.patch; do
      apply_single_patch "$patch_file" "$patch_target"
    done
  done
  echo "Finished applying patches"
  cd $GIT_ROOT
}

clean_up_patches() {
  for (( i=0; i<${#SUBMODULES[@]}; i++ )); do
    # get folder name
    folder_name=${SUBMODULES[i]}
    if [[ "$folder_name" == "torch-mlir" && "${BISHENGIR_SKIP_TORCH_MLIR_PATCHES:-0}" == "1" ]]; then
      echo "Skipping clean-up for torch-mlir"
      continue
    fi
    echo "Resetting" ${folder_name} "submodule patches."
    echo "[Warning] This will also reset changes you made to the submodule!"
    patch_target="$(resolve_patch_target_dir "$folder_name")"
    cd "$patch_target"
    git reset --hard HEAD
    git clean -df
  done
}

if [ -z "$GIT_ROOT" ]; then
  echo "Error: We're not in the AscendNPU IR repo" >&2
  exit 1
fi

if [[ -n "$OPTION" ]]; then
  if [[ "$OPTION" == "--clean-up" ]]; then
    clean_up_patches
    exit 0
  else
    echo "Unknown flag: $1"
    echo
    usage_and_exit
  fi
fi

clean_up_patches
apply_patches
