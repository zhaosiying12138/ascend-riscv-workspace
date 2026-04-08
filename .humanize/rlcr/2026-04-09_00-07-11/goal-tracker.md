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

### Plan Version: 1 (Updated: Round 0)

#### Plan Evolution Log
<!-- Document any changes to the plan with justification -->
| Round | Change | Reason | Impact on AC |
|-------|--------|--------|--------------|
| 0 | Initial plan | - | - |
| 0 | Restarted RLCR with the latest `humanize` dev `codex-only` install and permanent `jq` availability | The previous local install relied on an ad hoc `jq` path, which caused `rlcr-stop-gate.sh` and validator tests to fail with infrastructure errors; the new install plus permanent `jq` removes the false auto-stop behavior | Improves loop reliability without changing AC scope |

#### Active Tasks
<!-- Mainline tasks only: each task must directly advance the current round objective and carry routing metadata -->
| Task | Target AC | Status | Tag | Owner | Notes |
|------|-----------|--------|-----|-------|-------|
| Adapt the authoritative LLVM patch stack from `0057` onward on `b5cc222d7429fe6f18c787f633d5262fac2e676f` until `apply_patches.sh` succeeds cleanly | AC-1, AC-3 | in_progress | coding | claude | Current verified frontier is `0057`; `0051` has been regenerated and `0056` normalized to empty |
| Build the first authoritative `AscendNPU-IR/build/ascendnpu-ir-pinned` toolchain from the corrected patched tree | AC-1, AC-3 | pending | coding | claude | Must happen only after the repository-order replay is clean |
| Re-verify the live `triton-ascend -> HIVM -> LLVM MLIR -> LLVM IR -> asm -> object -> ELF` flow on rebuilt authoritative tools | AC-1, AC-2 | pending | coding | claude | Persist a real artifact bundle on the rebuilt baseline |
| Fix default Python/backend selection so `import triton.backends.ascend` succeeds in the default shell | AC-4, AC-5 | pending | coding | claude | Current default interpreter still resolves external `new_triton` |
| Run official FlashAttention acceptance for the fixed non-causal and causal cases and persist `metadata.json` / `validation.json` | AC-4, AC-5 | pending | coding | claude | Requires the authoritative toolchain and local backend install first |
| Run RVV disassembly checks against official FlashAttention hotspot symbols and persist evidence | AC-3, AC-5 | pending | coding | claude | Toy smoke exists; official hotspot evidence does not |
| Integrate the partitioned QEMU runtime into the official FlashAttention path and persist partition plans with accepted artifacts | AC-4, AC-5 | pending | coding | claude | Standalone partition smoke exists, but official path integration does not |

### Blocking Side Issues
<!-- Only issues that directly block current mainline progress belong here -->
| Issue | Discovered Round | Blocking AC | Resolution Path |
|-------|-----------------|-------------|-----------------|
| `humanize` codex-only gate depended on `jq` not present in the default PATH | 0 | Process support for all ACs | Reinstalled `humanize` dev codex-only and installed `jq` into `~/.local/bin`; verified stop-gate and finalize tests now pass |
| The authoritative shared LLVM patch frontier currently stops inside `0057-[Backport]-Refactoring-the-definition-of-program-points-in-data.patch` | 0 | AC-1, AC-3 | Normalize `0057`, then continue through `0058+` until repository-order replay is clean |

### Queued Side Issues
<!-- Non-blocking issues stay queued and must NOT replace the round objective -->
| Issue | Discovered Round | Why Not Blocking | Revisit Trigger |
|-------|-----------------|------------------|-----------------|
| Default Python imports external `new_triton` instead of the local Ascend backend | 0 | Important for end-to-end acceptance, but not needed to normalize the LLVM patch stack this round | Revisit immediately after the authoritative toolchain builds |
| Partition runtime remains standalone smoke-only | 0 | Needed for the official path, but not for the current `0057` patch-stack objective | Revisit after official FlashAttention single-instance acceptance works |

### Completed and Verified
<!-- Only move tasks here after Codex verification -->
| AC | Task | Completed Round | Verified Round | Evidence |
|----|------|-----------------|----------------|----------|
| AC-1, AC-3 | Shared LLVM preparation resolves `.deps/llvm-project-pinned` from `triton-ascend/cmake/llvm-hash.txt` to `b5cc222d7429fe6f18c787f633d5262fac2e676f` | 0 | 0 | `build-tools/prepare_llvm20_source.sh` now reads the `triton-ascend` hash, and direct verification showed `.deps/llvm-project-pinned` at `b5cc...` |
| AC-1, AC-3 | `0002`, `0015`, `0022`, `0050`, and regenerated `0051` have been normalized on the authoritative baseline; `0056` is skipped as an empty upstreamed patch | 0 | 0 | Repository-order replay now advances beyond `0056` and first fails in `0057` |
| AC-4 | Reinstalled `humanize` dev codex-only and fixed the false auto-stop infrastructure failure by making `jq` permanently available in default PATH | 0 | 0 | `test-stop-gate.sh` passes, `test-finalize-phase.sh` passes, and two direct calls to installed `rlcr-stop-gate.sh` both return `10` block instead of infrastructure failure |

### Explicitly Deferred
<!-- Items here require strong justification -->
| Task | Original AC | Deferred Since | Justification | When to Reconsider |
|------|-------------|----------------|---------------|-------------------|
