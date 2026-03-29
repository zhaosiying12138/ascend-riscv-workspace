#!/bin/bash

set -euo pipefail

GIT_ROOT=$(git rev-parse --show-toplevel 2>/dev/null)
if [[ -z "$GIT_ROOT" ]]; then
  echo "Error: Not in a git repository" >&2
  exit 1
fi

LLVM20_BRANCH="${BISHENGIR_LLVM20_BRANCH:-release/20.x}"
LLVM20_DIR="${BISHENGIR_LLVM20_DIR:-$GIT_ROOT/.deps/llvm-project-20x}"
LLVM20_REMOTE="${BISHENGIR_LLVM20_REMOTE:-https://github.com/llvm/llvm-project.git}"
LLVM20_LOCAL_MIRROR="${BISHENGIR_LLVM20_LOCAL_MIRROR:-$(dirname "$GIT_ROOT")/llvm-project-20x}"

mkdir -p "$(dirname "$LLVM20_DIR")"

if [[ ! -d "$LLVM20_DIR/.git" ]]; then
  if [[ -d "$LLVM20_LOCAL_MIRROR/.git" ]]; then
    git clone --quiet --local "$LLVM20_LOCAL_MIRROR" "$LLVM20_DIR" >/dev/null 2>&1
    git -C "$LLVM20_DIR" checkout --quiet "$LLVM20_BRANCH" >/dev/null 2>&1
  else
    git clone --quiet --branch "$LLVM20_BRANCH" --depth 1 "$LLVM20_REMOTE" "$LLVM20_DIR" >/dev/null 2>&1
  fi
else
  if [[ -d "$LLVM20_LOCAL_MIRROR/.git" ]]; then
    git -C "$LLVM20_DIR" remote set-url origin "$LLVM20_LOCAL_MIRROR"
  fi
  git -C "$LLVM20_DIR" fetch --quiet --depth 1 origin "$LLVM20_BRANCH" >/dev/null 2>&1
  git -C "$LLVM20_DIR" checkout --quiet -B "$LLVM20_BRANCH" "origin/$LLVM20_BRANCH" >/dev/null 2>&1
  git -C "$LLVM20_DIR" reset --hard "origin/$LLVM20_BRANCH" >/dev/null 2>&1
  git -C "$LLVM20_DIR" clean -fd >/dev/null 2>&1
fi

printf '%s\n' "$LLVM20_DIR"
