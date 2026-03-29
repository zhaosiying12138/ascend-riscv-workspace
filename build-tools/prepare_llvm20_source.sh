#!/bin/bash

set -euo pipefail

GIT_ROOT=$(git rev-parse --show-toplevel 2>/dev/null)
if [[ -z "$GIT_ROOT" ]]; then
  echo "Error: Not in a git repository" >&2
  exit 1
fi

LLVM_PINNED_COMMIT="${BISHENGIR_LLVM_COMMIT:-$(git rev-parse HEAD:third-party/llvm-project)}"
LLVM_PINNED_DIR="${BISHENGIR_LLVM_DIR:-$GIT_ROOT/.deps/llvm-project-pinned}"
LLVM_REMOTE_PRIMARY="${BISHENGIR_LLVM_REMOTE:-https://github.com/llvm/llvm-project.git}"
LLVM_REMOTE_FALLBACK="${BISHENGIR_LLVM_REMOTE_FALLBACK:-https://gitclone.com/github.com/llvm/llvm-project.git}"

LLVM_LOCAL_MIRROR_CANDIDATES=(
  "$GIT_ROOT/third-party/llvm-project"
  "$(dirname "$GIT_ROOT")/llvm-project"
  "$(dirname "$GIT_ROOT")/llvm-project-20x"
)

ensure_commit_present() {
  local repo_dir="$1"
  local commit="$2"

  if git -C "$repo_dir" rev-parse --verify "${commit}^{commit}" >/dev/null 2>&1; then
    return 0
  fi

  git -C "$repo_dir" remote set-url origin "$LLVM_REMOTE_PRIMARY" >/dev/null 2>&1 || true
  if git -C "$repo_dir" fetch --quiet --depth 1 origin "$commit" >/dev/null 2>&1; then
    return 0
  fi

  git -C "$repo_dir" remote set-url origin "$LLVM_REMOTE_FALLBACK" >/dev/null 2>&1 || true
  git -C "$repo_dir" fetch --quiet --depth 1 origin "$commit" >/dev/null 2>&1
}

clone_seed_repo() {
  local dst="$1"
  local candidate
  for candidate in "${LLVM_LOCAL_MIRROR_CANDIDATES[@]}"; do
    if [[ -d "$candidate/.git" ]]; then
      git clone --quiet --local "$candidate" "$dst" >/dev/null 2>&1 || continue
      return 0
    fi
  done

  git clone --quiet --no-checkout "$LLVM_REMOTE_PRIMARY" "$dst" >/dev/null 2>&1 || \
    git clone --quiet --no-checkout "$LLVM_REMOTE_FALLBACK" "$dst" >/dev/null 2>&1
}

mkdir -p "$(dirname "$LLVM_PINNED_DIR")"

if [[ ! -d "$LLVM_PINNED_DIR/.git" ]]; then
  clone_seed_repo "$LLVM_PINNED_DIR"
fi

ensure_commit_present "$LLVM_PINNED_DIR" "$LLVM_PINNED_COMMIT" || {
  echo "Error: failed to prepare pinned LLVM commit $LLVM_PINNED_COMMIT" >&2
  exit 1
}

git -C "$LLVM_PINNED_DIR" checkout --quiet --detach "$LLVM_PINNED_COMMIT" >/dev/null 2>&1
git -C "$LLVM_PINNED_DIR" reset --hard "$LLVM_PINNED_COMMIT" >/dev/null 2>&1
git -C "$LLVM_PINNED_DIR" clean -fd >/dev/null 2>&1

printf '%s\n' "$LLVM_PINNED_DIR"
