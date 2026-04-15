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

### Acceptance Criteria
<!-- Each criterion must be independently verifiable -->
<!-- Claude must extract or define these in Round 0 -->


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

---

## MUTABLE SECTION
<!-- Update each round with justification for changes -->

### Plan Version: 2 (Updated: Round 0 Review)

#### Plan Evolution Log
<!-- Document any changes to the plan with justification -->
| Round | Change | Reason | Impact on AC |
|-------|--------|--------|--------------|
| 0 | Initial plan | - | - |
| 0 | Review corrected mutable task routing and issue classification. | Round 0 only recorded bootstrap metadata; original-plan work on RVV, QEMU execution, numerical validation, and partitioned execution was misclassified as queued or omitted entirely. | Restores visibility for AC-1 through AC-7 execution. |
| 0 | Mutable tasks now reference `Plan AC-4` to `Plan AC-7` explicitly. | The immutable AC section was truncated during Round 0 initialization and cannot be edited safely in review. | Keeps remaining plan scope tracked despite immutable tracker drift. |
| 1 | Disabled the earliest direct next-head rewrite arm keyed only to `callerRa == 0x15daaul`; kept the later sequence-based arm as the live narrowing point. | Fresh Round 1 artifacts show `0x15daa` maps to materially different instruction neighborhoods between the two accepted shapes, so the old direct arm was stale address coupling rather than current-path evidence. | Narrows the AC-2 / AC-3 semantic repair surface without reopening already-verified artifact and partition lanes. |
| 1-review | Active tracking now names `Plan AC-5`, and the failing direct-arm runtime regression test is recorded as blocking. | The main active task already requires both accepted cases to pass tolerance, but the tracker labeled it only as AC-2 / AC-3; the touched runtime path also now diverges from an existing unit test. | Restores explicit tracking for numerical acceptance and safe validation on the modified runtime path. |
| 1-review | Queued tracking now records the missing public-path guest trace bundle artifacts from the fresh traced reruns. | Round 1's contract required guest trace evidence, but the fresh `--guest-trace` artifacts do not persist replay inputs such as `partition0_qemu_meta.bin` or stderr logs, so the sanctioned replay/debug lane is still unavailable on the current public path. | Keeps the trace-capture gap visible without displacing the AC-2 / AC-3 semantic-fix mainline. |
| 2-review | Reaffirmed the same recovery objective and left the mainline task active with no completion movement. | Round 2 created a contract, but the summary stayed as the untouched template, no fresh round-2 acceptance artifacts were produced, and the direct-arm regression mismatch remained unresolved. | Prevents false AC-2 / AC-3 / Plan AC-5 progress claims and keeps the tracker anchored to the last verified Round 1 evidence. |

#### Active Tasks
<!-- Mainline tasks only: each task must directly advance the current round objective and carry routing metadata -->
| Task | Target AC | Status | Tag | Owner | Notes |
|------|-----------|--------|-----|-------|-------|
| Localize and remove the remaining corruption on the sanctioned public vector path so both accepted cases pass tolerance without regressing the checked RVV hotspot proof or reintroducing the removed broad helper skips. | AC-2, AC-3, Plan AC-5 | in_progress | coding | claude | Fresh Round 1 reruns still complete both accepted cases on the public width-4 RVV path but fail tolerance: pre-edit `artifacts/flashattn-forward-round1-trace1/summary.json` recorded `22.625/Infinity` and `23.375/48320.0`; after disabling the stale direct `0x15daa` arm, `artifacts/flashattn-forward-round1-trace2/summary.json` improved absolute error slightly to `21.421875/Infinity` and `22.921875/Infinity` while keeping the noncausal RVV verifier green. Round 2 did not add fresher validated artifacts or repair the failing direct-arm regression unit, so these Round 1 summaries remain the latest verified mainline evidence. |

### Blocking Side Issues
<!-- Only issues that directly block current mainline progress belong here -->
| Issue | Discovered Round | Blocking AC | Resolution Path |
|-------|-----------------|-------------|-----------------|
| The sanctioned public RVV path still depends on fragile exact-address guest rewrite/bypass heuristics, and the accepted cases continue to fail tolerance even when the ordered partition path completes. | pre-0 | AC-2, AC-3 | Fresh Round 1 disassembly confirms the stale `0x15daa` landmark maps to different instruction neighborhoods across the two accepted shapes, so remaining repair work must keep removing or guarding address-coupled rewrites against the current ELF before another correctness rerun. |
| The touched runtime source no longer matches its direct-arm regression test: `test_explicit_guest_memref_copy_trace_reads_live_regs_and_rewrites_repaired_strides` still expects the removed `TRACE next-head-direct-arm caller-ra=` instrumentation and now fails. | 1-review | AC-2, AC-3, Plan AC-5 | Update or replace the direct-arm source-generation assertions so the modified runtime path has truthful regression coverage before claiming safe semantic progress on the public RVV/numerics path. |

### Queued Side Issues
<!-- Non-blocking issues stay queued and must NOT replace the round objective -->
| Issue | Discovered Round | Why Not Blocking | Revisit Trigger |
|-------|-----------------|------------------|-------------------|
| Full runtime-module validation is still narrower than the touched partition subset; earlier tracker history recorded unrelated failures outside the focused `-k` slice. | pre-0 | The focused partition/rejection subset now passes and the current blocker is RVV/numerics, not blanket runtime-module cleanup. | Revisit before claiming module-level validation for `cpu_driver.py`. |
| `scripts/replay_qemu_artifact.py` is still hard-coded to `partition0` debug files and cannot replay future multi-partition bundles directly. | pre-0 | This does not block the current AC-2/AC-3 semantic repair because the checked official partition artifacts already exist. | Revisit if multi-partition public-path failures need the sanctioned replay entrypoint again. |
| Fresh public `--guest-trace` reruns do not persist replayable debug artifacts such as `partition0_qemu_meta.bin`, command captures, or stderr trace logs, so the sanctioned trace/replay lane cannot be used on the new Round 1 artifacts. | 1-review | The current semantic fix can still be driven from fresh disassembly plus validation summaries, so this should not take over the round. | Revisit when the next round needs guest trace evidence or wants `scripts/replay_qemu_artifact.py` to work on current public-path bundles. |
| The immutable tracker section is incomplete relative to `docs/plan.md` and omits later acceptance criteria. | 0 | This is documentation debt in the frozen section, not the current execution blocker. | Revisit only if the loop is restarted and the tracker is regenerated from the plan. |

### Completed and Verified
<!-- Only move tasks here after Codex verification -->
| AC | Task | Completed Round | Verified Round | Evidence |
|----|------|-----------------|----------------|----------|
| AC-1, AC-2 | The official TTAdapter artifacts replay through explicit HFusion/HIVM handoff into non-empty LLVM IR for both accepted cases. | 11 | 11 | `artifacts/flashattn-hivm-sidecar-replay-round11-{noncausal,causal}/` contains `kernel.hivm.mlir`, lowered MLIR, and non-empty `kernel.ll`; this evidence remains present in the repo. |
| AC-1, Plan AC-4, Plan AC-5 | The public Python acceptance path runs the official FlashAttention forward entrypoint, emits per-case artifacts, and writes strict-JSON-safe validation summaries. | 36 | 0-review | `scripts/run_flashattn_forward_acceptance.py` and `tests/test_run_flashattn_forward_acceptance.py` are checked in; `pytest -q tests/test_run_flashattn_forward_acceptance.py` passed during this review (`7 passed`). |
| AC-3 | The sanctioned public vector artifact still shows symbol-scoped RVV setup, vector loads/stores, arithmetic, and reduction evidence in `_fwd_kernel`. | 35 | 0-review | `python scripts/verify_flashattn_rvv_kernel.py --artifact-dir artifacts/flashattn-forward-round35-rvv-rerun5/noncausal/006b6dae3fae4131f12fd328ceeb9ff6eaa6f384693298e4b3c808b6ac2aa0e3` passed during this review and reported `vsetivli`, vector loads/stores, arithmetic, and explicit `vfredmax.vs` / `vfredosum.vs`. |
| Plan AC-6, Plan AC-7 | The checked official partition runtime emits ordered plan artifacts, rejects malformed metadata deterministically, and keeps the public entrypoint forward-only. | 39 | 0-review | `pytest -q triton-ascend/python/test/unit/runtime/test_driver.py -k 'partition_plan_uses_per_argument_axes_and_local_grid_y or partition_rejection_artifact_is_emitted_before_raise or partition_dependency_cycle_emits_rejection_artifact or partition_ordered_linkage_copies_into_consumer_wave or partition_same_wave_linkage_emits_rejection_artifact or partition_reverse_wave_linkage_emits_rejection_artifact or partition_negative_linkage_arg_emits_rejection_artifact or partition_malformed_dependency_emits_rejection_artifact or partition_malformed_linkage_emits_rejection_artifact or partition_non_integer_worker_emits_rejection_artifact or partition_zero_worker_emits_rejection_artifact_without_launch or partition_negative_worker_emits_rejection_artifact_without_launch or partition_malformed_arg_indices_emit_rejection_artifact or partition_malformed_axis_emits_rejection_artifact or partition_non_integral_dependency_emits_rejection_artifact or partition_non_integral_linkage_emits_rejection_artifact or no_zfh_guest_runner_uses_external_fp16_helpers'` passed during this review (`17 passed, 17 deselected`), and the checked artifacts exist at `artifacts/flashattn-forward-round39-partition-ordered-rerun1/{noncausal,causal}/*/partition_plan.json` plus `artifacts/flashattn-forward-round39-partition-rejection-rerun1/{noncausal,causal}/*/partition_rejection.json`. |

### Explicitly Deferred
<!-- Items here require strong justification -->
| Task | Original AC | Deferred Since | Justification | When to Reconsider |
|------|-------------|----------------|---------------|-------------------|
| None. | - | - | Plan-required work should remain either active or completed; Round 0's attempted queueing of AC-6 / AC-7 was rejected because the repo already contains that implementation and the remaining unfinished frontier is AC-2 / AC-3. | - |
