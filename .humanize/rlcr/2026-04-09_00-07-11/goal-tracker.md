# Goal Tracker

<!--
This file tracks the ultimate goal, acceptance criteria, and plan evolution.
It prevents goal drift by maintaining a persistent anchor across all rounds.

RULES:
- IMMUTABLE SECTION: Do not modify after initialization
- MUTABLE SECTION: Update each round, but document all changes
- Every task must be in one of: Active, Completed, or Deferred
- Deferred items require explicit justification
-->

## IMMUTABLE SECTION
<!-- Do not modify after initialization -->

### Ultimate Goal

Build a first working path that takes the official Triton FlashAttention
forward kernel from `flash_attn/flash_attn_triton.py`, lowers it through
`triton-ascend` and `AscendNPU-IR`, explicitly passes through `HIVM`, and
produces a `RISCV64` backend with the `V` extension that can:

- run transparently through `qemu-riscv64` from Python
- show meaningful RVV code generation in FlashAttention hotspots
- preserve a vector-friendly lowering path through upstream dialects
- support future vectorized transcendental math lowering with scalar/libm
  fallback only where hardware support is currently absent
- provide a partitioned execution mechanism that can launch multiple
  `qemu-riscv64` instances, synchronize them, and move dependency data between
  them

The first delivery remains forward only and uses the official FlashAttention
Triton source unchanged as the kernel source of truth.

### Acceptance Criteria

Following TDD philosophy, each criterion includes positive and negative tests for deterministic verification.

- AC-1: The official FlashAttention forward lowering path reaches `HIVM`, then reaches RISCV64 LLVM IR and ELF through the `triton-ascend -> AscendNPU-IR` path.
  - Positive Tests (expected to PASS):
    - The official FlashAttention forward kernel emits `TTIR`.
    - The same path emits `HIVM` as an explicit artifact.
    - The emitted `HIVM` is lowered by `AscendNPU-IR` to LLVM dialect MLIR and LLVM IR carrying `riscv64-unknown-linux-gnu`, `target-cpu`, `target-features`, and `target-abi`.
    - The backend can generate `kernel.s`, `kernel.o`, and `kernel.elf` for a minimal accepted kernel path.
  - Negative Tests (expected to FAIL):
    - The path bypasses `HIVM`.
    - The path requires the Ascend NPU binary generation flow to continue.
    - The generated LLVM IR or ELF path lacks RISCV64 triple and RVV target metadata.

- AC-2: The RISCV64 path preserves a vector-friendly upstream lowering shape instead of scalarizing too early.
  - Positive Tests (expected to PASS):
    - `HIVM` / `HFusion` patterns lower into a pipeline built from upstream `LLVM`, `arith`, `math`, `scf`, `affine`, and `vector` dialects.
    - Intermediate IR inspection can show vector-friendly structure for accepted hotspot paths.
    - Unsupported transcendental math such as `exp2f` can be isolated behind scalar/libm fallback without forcing surrounding loops to become permanently scalar.
  - Negative Tests (expected to FAIL):
    - The RISCV path scalarizes `HIVM` / `HFusion` patterns immediately into plain scalar loops with no vector-friendly structure left.
    - Unsupported math ops force the entire hotspot path to remain scalar.
    - The implementation treats scalar libm fallback as the final design rather than a temporary substitution point for future vectorized math lowering.

- AC-3: The generated FlashAttention hotspot code uses RVV in a meaningful and reproducible way.
  - Positive Tests (expected to PASS):
    - FlashAttention hotspot symbols include `vsetvli`.
    - The hotspot includes vector loads and stores.
    - The hotspot includes vector arithmetic in `QK` / `PV` paths and vectorized reduction-style code in softmax-related paths.
    - RVV checks are symbol-scoped and fail if only scalar loops remain.
  - Negative Tests (expected to FAIL):
    - RVV instructions appear only in helper code or unrelated symbols.
    - Only scalar `flw` / `fadd.s` / `fsw` style loops appear in the FlashAttention hotspot.
    - RVV generation depends on accidental non-reproducible backend behavior.

- AC-4: Python execution of the official FlashAttention forward path automatically routes through `qemu-riscv64`.
  - Positive Tests (expected to PASS):
    - The public Python path keeps using the official FlashAttention Triton kernel.
    - The backend/runtime transparently compiles and runs through `qemu-riscv64`.
    - Cached artifacts can be reused for repeated accepted shapes.
  - Negative Tests (expected to FAIL):
    - The user must manually invoke QEMU.
    - The path depends on guest-side Python.
    - The path only emits artifacts and never actually executes them from Python.

- AC-5: The fixed forward acceptance matrix is numerically validated end to end.
  - Positive Tests (expected to PASS):
    - `bias=None`, `causal=False`, `fp16`, `B=1`, `H=2`, `S=128`, `D=64` matches a host reference within tolerance.
    - `bias=None`, `causal=True`, `fp16`, `B=1`, `H=2`, `S=128`, `D=64` matches a host reference within tolerance.
    - Validation records `max_abs_err` and `max_rel_err` under `artifacts/`.
  - Negative Tests (expected to FAIL):
    - Validation is performed only on toy kernels.
    - The official kernel file is modified instead of used as-is.
    - Numerical success is claimed without host reference comparison.

## MUTABLE SECTION
<!-- Update each round with justification for changes -->

### Plan Version: 1 (Updated: Round 3)

#### Plan Evolution Log
<!-- Document any changes to the plan with justification -->
| Round | Change | Reason | Impact on AC |
|-------|--------|--------|--------------|
| 0 | Initial plan | - | - |
| 0 | Restarted RLCR with the latest `humanize` dev `codex-only` install and permanent `jq` availability | The previous local install relied on an ad hoc `jq` path, which caused `rlcr-stop-gate.sh` and validator tests to fail with infrastructure errors; the new install plus permanent `jq` removes the false auto-stop behavior | Improves loop reliability without changing AC scope |
| 0 | Codex review corrected the mutable tracker after `0057` normalization advanced the live frontier to `0059`, removed resolved infrastructure from current blockers and AC completion, and restored explicit AC-6 / AC-7 task mapping in the remaining work | The prior mutable state still pointed at `0057`, treated the resolved `jq` fix as AC-4 progress, and left partition/runtime scope under-tracked relative to `docs/plan.md` | Keeps the remaining work aligned with AC-1 through AC-7 despite the immutable setup omission |
| 1 | Codex review verified that regenerated `0059` now replays on the authoritative baseline and moved the live LLVM blocker to `0066-[Huawei][LLVM]-Fix-double-free-dead-alloc-and-store.patch` | Round 1 advanced the repository-order replay beyond `0059`, but the mutable tracker still named `0059` as the current blocker even though `apply_patches.sh` now fails later in `mlir/lib/Dialect/MemRef/Utils/MemRefUtils.cpp` | Keeps AC-1 / AC-3 mainline work anchored to the real next blocker |
| 2 | Codex review verified that adapted `0066` now replays on the authoritative baseline and moved the live LLVM blocker to `0067-[Backport][MLIR]-Fix-multiple-func-return-problem---114017.patch` while rejecting the narrowed Round 2 stop condition | Round 2 no longer fails in `MemRefUtils.cpp`, but `apply_patches.sh` still exits non-zero with live Bufferization merge conflicts and the mutable tracker was left anchored to `0066` even after the summary acknowledged `0067` | Keeps AC-1 / AC-3 mainline work aligned to the real frontier and preserves the directive to continue repository-order repair until replay is clean |
| 3 | Regenerated `0067` for the authoritative `b5cc...` baseline, restored clean repository-order replay, and moved the active mainline from patch repair to the first pinned `AscendNPU-IR` rebuild | `build-tools/apply_patches.sh` now exits `0`, so the remaining AC-1 / AC-3 work is no longer blocked on LLVM patch replay; the next real integration front is the authoritative CPU-runner toolchain build and its source-level API drift | Keeps the loop anchored to the first real pinned toolchain build instead of continuing to treat `0067` as the live blocker |
| 3 | Codex review kept Round 3 open after clean replay because the authoritative toolchain, official artifact bundle, and official acceptance path remain unfinished, and the current acceptance script still cannot emit the required compiler/runtime artifacts | Round 3 summary explicitly left the pinned build, default Python fix, official FlashAttention acceptance, RVV evidence, and partitioned official-path rerun for later; additionally, `scripts/run_flashattn_forward_acceptance.py` currently writes only validation summaries and never plumbs `emit_artifacts_dir` to Triton | Keeps AC-1 through AC-7 anchored to executable acceptance work instead of treating toolchain preparation as completion |
| 3 | Cleared the stale CUDA blocker after rechecking the live default shell and confirmed the remaining round blockers are toolchain/configuration issues, not host CUDA availability | A direct `python` check on 2026-04-14 showed `torch.cuda.is_available() == True`; the earlier `False` result came from sandboxed review execution rather than the real shell used for repo work | Prevents host-tooling noise from displacing the real AC-1 / AC-4 blockers |

#### Active Tasks
<!-- Mainline tasks only: each task must directly advance the current round objective and carry routing metadata -->
| Task | Target AC | Status | Tag | Owner | Notes |
|------|-----------|--------|-----|-------|-------|
| Build the first authoritative `AscendNPU-IR/build/ascendnpu-ir-pinned` toolchain from the corrected patched tree | AC-1, AC-3 | in_progress | coding | claude | `build.sh --enable-cpu-runner` now reconfigures the pinned tree with `clang project is enabled`; low-parallel follow-up builds progress through the Clang libraries, but `build/ascendnpu-ir-pinned/bin/mlir-opt` and `build/ascendnpu-ir-pinned/bin/clang` are still not present yet |
| Preserve vector-friendly `HIVM` / `HFusion` lowering on the official FlashAttention hotspot and confine scalar/libm fallback to unsupported transcendental ops only | AC-2, AC-3 | pending | coding | claude | This must be demonstrated on official-path IR, not only on smoke kernels |
| Re-verify the live `triton-ascend -> HIVM -> LLVM MLIR -> LLVM IR -> asm -> object -> ELF` flow on rebuilt authoritative tools | AC-1, AC-2 | pending | coding | claude | Persist a real official-path artifact bundle on the rebuilt baseline |
| Fix default Python/backend selection so `import triton.backends.ascend` succeeds in the default shell | AC-4, AC-5 | pending | coding | claude | Current default interpreter still resolves external `new_triton` |
| Run official FlashAttention acceptance for the fixed non-causal and causal cases and persist `metadata.json` / `validation.json` | AC-4, AC-5, AC-7 | pending | coding | claude | Keep `flash_attn/flash_attn_triton.py` unchanged, reject unsupported modes explicitly, and plumb `emit_artifacts_dir` so the official path emits `metadata.json` plus the required `kernel.*` bundle |
| Run RVV disassembly checks against official FlashAttention hotspot symbols and persist evidence | AC-2, AC-3, AC-5 | pending | coding | claude | Toy smoke exists, but there is still no official hotspot evidence |
| Integrate the partitioned QEMU runtime into the official FlashAttention path and persist partition plans with accepted artifacts | AC-4, AC-6, AC-7 | pending | coding | claude | Generic launcher support exists, but official-path integration and dependency-aware validation do not |

### Blocking Side Issues
<!-- Only issues that directly block current mainline progress belong here -->
| Issue | Discovered Round | Blocking AC | Resolution Path |
|-------|-----------------|-------------|-----------------|
| The default Python environment resolves external `new_triton` and still cannot import `triton.backends.ascend` | 0 | AC-4, AC-5 | Make the workspace-local `triton-ascend` installation the default import target before rerunning official FlashAttention acceptance |
| The authoritative pinned rebuild still has not produced `mlir-opt` and `clang` under `build/ascendnpu-ir-pinned/bin` or `install/ascendnpu-ir-pinned/bin`, so the official RISCV CPU toolchain is not yet fully verified as the live source of truth | 3 | AC-1, AC-3, AC-4 | Finish the clang-enabled low-parallel rebuild (or another authoritative pinned-build completion path) and then re-verify all required tool paths before rerunning official FlashAttention acceptance |

### Queued Side Issues
<!-- Non-blocking issues stay queued and must NOT replace the round objective -->
| Issue | Discovered Round | Why Not Blocking | Revisit Trigger |
|-------|-----------------|------------------|-----------------|

### Completed and Verified
<!-- Only move tasks here after Codex verification -->
| AC | Task | Completed Round | Verified Round | Evidence |
|----|------|-----------------|----------------|----------|
| AC-1, AC-3 | Shared LLVM preparation resolves `.deps/llvm-project-pinned` from `triton-ascend/cmake/llvm-hash.txt` to `b5cc222d7429fe6f18c787f633d5262fac2e676f` | 0 | 0 | `build-tools/prepare_llvm20_source.sh` now reads the `triton-ascend` hash, and direct verification showed `.deps/llvm-project-pinned` at `b5cc...` |
| AC-1, AC-3 | `0002`, `0015`, `0022`, `0050`, regenerated `0051`, empty `0056`, and normalized-empty `0057` now replay on the authoritative baseline; `0058` is reverse-applicable | 0 | 0 | `env BISHENGIR_SKIP_TORCH_MLIR_PATCHES=1 build-tools/apply_patches.sh` now skips `0057`, skips `0058`, and first fails in `0059` |
| AC-1, AC-3 | Regenerated `0059` now replays on the authoritative baseline and the first live blocker moves to `0066` in `mlir/lib/Dialect/MemRef/Utils/MemRefUtils.cpp` | 1 | 1 | Direct replay of `env BISHENGIR_SKIP_TORCH_MLIR_PATCHES=1 build-tools/apply_patches.sh` on Round 1 reset the pinned tree, skipped `0056` and `0057` as empty, skipped `0058` as reverse-applicable, and failed later with `Hunk #2 NOT MERGED at 188-192` while applying `0066` |
| AC-1, AC-3 | Adapted `0066` now replays on the authoritative baseline and the first live blocker moves to `0067` in the Bufferization multiple-return path | 2 | 2 | Direct replay of `env BISHENGIR_SKIP_TORCH_MLIR_PATCHES=1 build-tools/apply_patches.sh` on Round 2 reset the pinned tree, applied adapted `0066`, and then failed in `0067` with `NOT MERGED` hunks in `mlir/lib/Dialect/Bufferization/Transforms/FuncBufferizableOpInterfaceImpl.cpp` and `mlir/lib/Dialect/Bufferization/Transforms/OneShotModuleBufferize.cpp` |
| AC-1, AC-3 | Regenerated `0067` now replays on the authoritative baseline and `build-tools/apply_patches.sh` exits `0` cleanly in repository order | 3 | 3 | Direct replay of `env BISHENGIR_SKIP_TORCH_MLIR_PATCHES=1 build-tools/apply_patches.sh` on Round 3 reset `.deps/llvm-project-pinned`, applied `0067` plus later patches, and finished with `Finished applying patches` and exit code `0` |

### Explicitly Deferred
<!-- Items here require strong justification -->
| Task | Original AC | Deferred Since | Justification | When to Reconsider |
|------|-------------|----------------|---------------|-------------------|
