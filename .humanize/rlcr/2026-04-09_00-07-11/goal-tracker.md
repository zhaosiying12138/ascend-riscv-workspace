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

### Plan Version: 1 (Updated: Round 5)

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
| 3 | Codex review kept Round 3 open after clean replay because the authoritative toolchain, official artifact bundle, and official acceptance path remained unfinished, and the then-current acceptance script could not emit the required compiler/runtime artifacts | Round 3 summary explicitly left the pinned build, default Python fix, official FlashAttention acceptance, RVV evidence, and partitioned official-path rerun for later; at that point, `scripts/run_flashattn_forward_acceptance.py` wrote only validation summaries and did not yet plumb `emit_artifacts_dir` to Triton | Keeps AC-1 through AC-7 anchored to executable acceptance work instead of treating toolchain preparation as completion |
| 3 | Cleared the stale CUDA blocker after rechecking the live default shell and confirmed the remaining round blockers are toolchain/configuration issues, not host CUDA availability | A direct `python` check on 2026-04-14 showed `torch.cuda.is_available() == True`; the earlier `False` result came from sandboxed review execution rather than the real shell used for repo work | Prevents host-tooling noise from displacing the real AC-1 / AC-4 blockers |
| 3 | Codex review verified that the official acceptance driver now injects `emit_artifacts_dir` per case, so the remaining gap is rerunning the official path and extending it to carry partition dependency/linkage metadata | `scripts/run_flashattn_forward_acceptance.py` now wraps `_fwd_kernel.run` inside `emit_case_artifacts`, but `artifacts/flashattn-forward/` is still empty and the script still exposes only worker/axis/arg-name partition controls | Keeps AC-1 through AC-7 focused on the still-missing official artifact, RVV, validation, and partition evidence instead of redoing already-landed plumbing |
| 4 | Extended the public FlashAttention acceptance driver to expose partition dependency/linkage metadata, so the remaining AC-6 work is the official-path rerun rather than missing driver surface area | `scripts/run_flashattn_forward_acceptance.py` now forwards `--partition-dependencies` and `--partition-linkages` into `TRITON_QEMU_PARTITION_DEPENDENCIES` / `TRITON_QEMU_PARTITION_LINKAGES`, and `python -m py_compile scripts/run_flashattn_forward_acceptance.py` passed | Removes a solved public-driver blocker and keeps the round anchored to real execution on the official path |
| 4 | Verified that `triton-ascend` editable install now configures against `LLVM_SYSPATH=/.../build/ascendnpu-ir-pinned`, but the build still fails because the pinned toolchain is missing `libMLIRDLTITransformOps.a` | `python -m pip install -e triton-ascend/python --no-build-isolation --no-deps` now gets past MLIR package discovery and writes fresh build files, but `ninja` stops with `missing and no known rule to make it` for `build/ascendnpu-ir-pinned/lib/libMLIRDLTITransformOps.a` | Collapses the default-Python blocker back onto the authoritative pinned build instead of treating it as an independent packaging mystery |
| 5 | Cleared the startup blockers on the official public path by rebuilding the pinned toolchain, restoring workspace-local `triton-ascend` imports in plain `python`, and reworking the RISCV guest launcher around TTAdapter ABI metadata | The official FlashAttention path now emits non-causal public artifacts through `kernel.elf` instead of stalling before execution, so the live frontier moved from setup to guest runtime validation | Advances AC-1, AC-4, and AC-5 from environment repair to executable artifact validation |
| 5 | Isolated the remaining non-causal QEMU blocker to the real guest `expf` + `logf` libm path rather than toolchain resolution or launcher argument packing | Trace-enabled and stub-linked reproductions now show the guest launcher reaches `meta.bin` loading, grid parsing, and active tensor setup successfully, while replacing the real libm math path removes the fatal runtime behavior | Narrows AC-4 and AC-5 blocking work to guest math/runtime compatibility without changing the official kernel source |

#### Active Tasks
<!-- Mainline tasks only: each task must directly advance the current round objective and carry routing metadata -->
| Task | Target AC | Status | Tag | Owner | Notes |
|------|-----------|--------|-----|-------|-------|
| Build the first authoritative `AscendNPU-IR/build/ascendnpu-ir-pinned` toolchain from the corrected patched tree | AC-1, AC-3 | pending | coding | claude | The pinned toolchain startup blocker is cleared in the live shell; keep final closure tied to the official public-path rerun and Codex verification rather than to a standalone build log |
| Preserve vector-friendly `HIVM` / `HFusion` lowering on the official FlashAttention hotspot and confine scalar/libm fallback to unsupported transcendental ops only | AC-2, AC-3 | pending | coding | claude | This must be demonstrated on official-path IR, not only on smoke kernels |
| Re-verify the live `triton-ascend -> HIVM -> LLVM MLIR -> LLVM IR -> asm -> object -> ELF` flow on rebuilt authoritative tools | AC-1, AC-2 | in_progress | coding | claude | The official non-causal public path now emits `kernel.ttir.mlir`, `kernel.ttadapter.mlir`, `kernel.llir.mlir`, `kernel.llvm.mlir`, `kernel.ll`, `kernel.s`, `kernel.o`, and `kernel.elf`; the remaining work is to close the guest runtime blocker and rerun validation on the same path |
| Fix default Python/backend selection so `import triton.backends.ascend` succeeds in the default shell | AC-4, AC-5 | pending | coding | claude | The plain-`python` import blocker is cleared in the live shell; keep final closure tied to the official public-path validation run rather than to the editable install step alone |
| Run official FlashAttention acceptance for the fixed non-causal and causal cases and persist `metadata.json` / `validation.json` | AC-4, AC-5, AC-7 | in_progress | coding | claude | Keep `flash_attn/flash_attn_triton.py` unchanged; the non-causal official rerun now reaches guest launcher startup and artifact emission, and the remaining blocker is the real guest `expf` + `logf` libm path under QEMU |
| Run RVV disassembly checks against official FlashAttention hotspot symbols and persist evidence | AC-2, AC-3, AC-5 | pending | coding | claude | Toy smoke exists, but there is still no official hotspot evidence |
| Integrate the partitioned QEMU runtime into the official FlashAttention path and persist partition plans with accepted artifacts | AC-4, AC-6, AC-7 | pending | coding | claude | The public driver now exposes dependency/linkage metadata inputs; the remaining work is an official-path supported rerun plus negative-path rejection evidence |

### Blocking Side Issues
<!-- Only issues that directly block current mainline progress belong here -->
| Issue | Discovered Round | Blocking AC | Resolution Path |
|-------|-----------------|-------------|-----------------|
| The official non-causal public-path guest ELF still fails under `qemu-riscv64` when the lowered FlashAttention kernel links the real `expf` + `logf` libm path | 5 | AC-4, AC-5 | Keep the TTAdapter-ABI guest launcher fixed, then isolate or replace the problematic guest math/runtime path without perturbing the surrounding vector-friendly lowering |
| Official causal validation and official RVV hotspot proof remain blocked until the non-causal guest runtime completes end to end and emits `validation.json` on the authoritative public path | 5 | AC-2, AC-3, AC-5 | Close the non-causal runtime blocker first, then rerun the causal case and symbol-scoped disassembly checks on the same authoritative artifact bundle |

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
| AC-1, AC-4, AC-5 | The official FlashAttention acceptance driver now injects per-case `emit_artifacts_dir` through `_fwd_kernel.run` without modifying `flash_attn/flash_attn_triton.py` | 3 | 3 | `scripts/run_flashattn_forward_acceptance.py` adds `emit_case_artifacts`, and direct wrapper smoke verified that it forwards `emit_artifacts_dir` and restores the original `run` entrypoint afterward |
| AC-4, AC-6, AC-7 | The public FlashAttention acceptance driver now exposes partition dependency/linkage metadata alongside per-case artifact emission | 4 | 4 | `scripts/run_flashattn_forward_acceptance.py` adds `--partition-dependencies` / `--partition-linkages`, forwards them into `TRITON_QEMU_PARTITION_DEPENDENCIES` / `TRITON_QEMU_PARTITION_LINKAGES`, and `python -m py_compile scripts/run_flashattn_forward_acceptance.py` passed |

### Explicitly Deferred
<!-- Items here require strong justification -->
| Task | Original AC | Deferred Since | Justification | When to Reconsider |
|------|-------------|----------------|---------------|-------------------|
