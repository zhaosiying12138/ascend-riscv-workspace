#!/bin/bash

set -euo pipefail

GIT_ROOT=$(git rev-parse --show-toplevel 2>/dev/null)
if [[ -z "$GIT_ROOT" ]]; then
  echo "Error: Not in a git repository" >&2
  exit 1
fi

WORKSPACE_ROOT="$(dirname "$GIT_ROOT")"
TRITON_LLVM_HASH_FILE="${BISHENGIR_TRITON_LLVM_HASH_FILE:-$WORKSPACE_ROOT/triton-ascend/cmake/llvm-hash.txt}"

resolve_llvm_pinned_commit() {
  if [[ -n "${BISHENGIR_LLVM_COMMIT:-}" ]]; then
    printf '%s\n' "${BISHENGIR_LLVM_COMMIT}"
    return 0
  fi

  if [[ -f "$TRITON_LLVM_HASH_FILE" ]]; then
    local triton_commit
    triton_commit="$(tr -d '[:space:]' < "$TRITON_LLVM_HASH_FILE")"
    if [[ "$triton_commit" =~ ^[0-9a-f]{40}$ ]]; then
      printf '%s\n' "$triton_commit"
      return 0
    fi
    echo "Error: invalid LLVM commit in $TRITON_LLVM_HASH_FILE" >&2
    exit 1
  fi

  git rev-parse HEAD:third-party/llvm-project
}

LLVM_PINNED_COMMIT="$(resolve_llvm_pinned_commit)"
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
  if git -C "$repo_dir" fetch --quiet --depth 5000 origin \
      release/20.x:refs/remotes/origin/release/20.x \
      main:refs/remotes/origin/main >/dev/null 2>&1; then
    if git -C "$repo_dir" rev-parse --verify "${commit}^{commit}" >/dev/null 2>&1; then
      return 0
    fi
  fi

  git -C "$repo_dir" remote set-url origin "$LLVM_REMOTE_FALLBACK" >/dev/null 2>&1 || true
  if git -C "$repo_dir" fetch --quiet --depth 1 origin "$commit" >/dev/null 2>&1; then
    return 0
  fi
  if git -C "$repo_dir" fetch --quiet --depth 5000 origin \
      release/20.x:refs/remotes/origin/release/20.x \
      main:refs/remotes/origin/main >/dev/null 2>&1; then
    git -C "$repo_dir" rev-parse --verify "${commit}^{commit}" >/dev/null 2>&1
    return $?
  fi
  return 1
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

rm -f "$LLVM_PINNED_DIR/.git/index.lock"
git -C "$LLVM_PINNED_DIR" reset --hard HEAD >/dev/null 2>&1
git -C "$LLVM_PINNED_DIR" clean -fd >/dev/null 2>&1
git -C "$LLVM_PINNED_DIR" checkout --quiet --detach "$LLVM_PINNED_COMMIT" >/dev/null 2>&1
git -C "$LLVM_PINNED_DIR" reset --hard "$LLVM_PINNED_COMMIT" >/dev/null 2>&1
git -C "$LLVM_PINNED_DIR" clean -fd >/dev/null 2>&1

printf '%s\n' "$LLVM_PINNED_DIR"
