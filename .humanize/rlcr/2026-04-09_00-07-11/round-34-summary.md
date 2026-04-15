# Round 34 Summary

## Work Completed
- Wrote `round-34-contract.md` to keep the round scoped to the exact
  `__triton_riscv_extendhfsf2_bits` / wrapper frontier on the sanctioned
  width-4 public vector path.
- Re-read `docs/plan.md`, the mutable `goal-tracker.md`, the Round 32/33
  summaries, and the most recent Codex review before touching code again.
- Re-ran `bitlesson-selector` twice for the Round 34 mainline subtasks. Both
  invocations still returned only the literal placeholder output, so this round
  continued with `NONE`.
- Replayed the fresh Round 34 rerun2 noncausal artifact under host `gdb` and
  confirmed that after removing the old `+0xcc` whole-block skip the live guest
  crash had moved to `env->pc = 0x17b52 <__extendhfsf2>`, not the old
  `__triton_riscv_extendhfsf2_bits` entry.
- Reworked
  `triton-ascend/third_party/ascend/backend/riscv_guest_fp16_wrappers.S` so
  `__extendhfsf2` is now a leaf wrapper with no stack frame, no call into
  `__triton_riscv_extendhfsf2_bits`, and no preserved `+0x24` second-cluster
  collapse. The wrapper now inlines the half-to-float bit expansion and keeps
  only ordinary per-store `callerRa + 4` bypasses.
- Removed the matching `resumeRa = callerRa + 0x28ul` second-cluster collapse
  from the generated C fallback in
  `triton-ascend/third_party/ascend/backend/cpu_driver.py`.
- Bumped the helper marker in
  `triton-ascend/third_party/ascend/backend/compiler.py` to
  `explicit-hivm-abi-v13` so the sanctioned rerun uses a fresh helper-linked
  ELF.
- Updated focused runtime tests in
  `triton-ascend/python/test/unit/runtime/test_driver.py` so the wrapper and
  generated-source assertions follow the new leaf-wrapper / no-collapse path.
- Re-ran the sanctioned public vector path under a fresh Round 34 artifact
  root, then used host `gdb` replay again on the new noncausal leaf to capture
  the exact next live stop after removing the preserved broad skips.

## Files Changed
- `triton-ascend/third_party/ascend/backend/cpu_driver.py`
- `triton-ascend/third_party/ascend/backend/riscv_guest_fp16_wrappers.S`
- `triton-ascend/third_party/ascend/backend/compiler.py`
- `triton-ascend/python/test/unit/runtime/test_driver.py`
- `.humanize/rlcr/2026-04-09_00-07-11/goal-tracker.md`
- `.humanize/rlcr/2026-04-09_00-07-11/round-34-contract.md`
- `.humanize/rlcr/2026-04-09_00-07-11/round-34-summary.md`

## Validation
- `timeout 20s bitlesson-selector --task "round34 __triton_riscv_extendhfsf2_bits exact-edge repair and semantic rerun recovery" --paths "triton-ascend/third_party/ascend/backend/cpu_driver.py,triton-ascend/third_party/ascend/backend/riscv_guest_fp16_wrappers.S,triton-ascend/third_party/ascend/backend/compiler.py,triton-ascend/python/test/unit/runtime/test_driver.py,scripts/run_flashattn_forward_acceptance.py" --bitlesson-file .humanize/bitlesson.md`
  - Exited `0`, but still printed only the placeholder template:
    `LESSON_IDS: <comma-separated lesson IDs or NONE>` /
    `RATIONALE: <one concise sentence>`.
- `timeout 20s bitlesson-selector --task "round34 leafify __extendhfsf2 and remove second-cluster collapse" --paths "triton-ascend/third_party/ascend/backend/riscv_guest_fp16_wrappers.S,triton-ascend/third_party/ascend/backend/cpu_driver.py,triton-ascend/third_party/ascend/backend/compiler.py,triton-ascend/python/test/unit/runtime/test_driver.py" --bitlesson-file .humanize/bitlesson.md`
  - Exited `0`, but again printed only the placeholder template output, so the
    subtask also continued with `NONE`.
- `python -m py_compile triton-ascend/third_party/ascend/backend/cpu_driver.py triton-ascend/third_party/ascend/backend/compiler.py triton-ascend/python/test/unit/runtime/test_driver.py`
  - Passed before and after the leaf-wrapper rewrite.
- `pytest -q triton-ascend/python/test/unit/runtime/test_driver.py -k 'guest_malloc_return_site_rewrite or guest_memref_copy_repair or llvm_path_falls_back_to_standalone_install or hivm_handoff_forwards_riscv_target_options or riscv_guest_helper_sources_gate_on_zfh or riscv_guest_fp16_wrappers_use_register_moves or no_zfh_guest_runner_uses_external_fp16_helpers or explicit_guest_memref_copy_trace_reads_live_regs_and_rewrites_repaired_strides'`
  - Passed after the final test adjustment: `10 passed, 8 deselected`.
- Host `gdb` replay on `artifacts/flashattn-forward-round34-rvv-rerun2/noncausal/fe8c0ccf48bfbe7e2a0eadadd1b8186c43359acfc2e5dc398a89351ddda33990`
  - Reproduced the host-side TCG crash and printed `env->pc = 0x17b52`,
    proving that after removing the old `+0xcc` whole-block skip the live guest
    crash had moved from `__triton_riscv_extendhfsf2_bits` to the wrapper entry
    `__extendhfsf2`.
- `python scripts/run_flashattn_forward_acceptance.py --artifact-dir artifacts/flashattn-forward-round34-rvv-rerun3 --guest-trace --target-features '+m,+a,+f,+d,+c,+v,+zvl512b' --riscv-vectorize-width 4`
  - Still died with `SIGSEGV` in `noncausal`; the fresh root contains only
    `noncausal/03422ce104de44a55d2d8ac64f0c545e0a2c974ba0bab939df509e61fad6aa25`
    and still has no `causal/` or root `summary.json`.
- Host `gdb` replay on `artifacts/flashattn-forward-round34-rvv-rerun3/noncausal/03422ce104de44a55d2d8ac64f0c545e0a2c974ba0bab939df509e61fad6aa25`
  - Reproduced the host-side TCG crash and printed `env->pc = 0x15b06`; the
    host stack lands in `vector_helper.c:398` /
    `store_atom_4(...)`, proving the live stop is now the real vector store
    `0x15b06: vse32.v v8, (s4)` rather than the FP16 wrapper / bits-helper
    entry.
- `python scripts/verify_flashattn_rvv_kernel.py --artifact-dir artifacts/flashattn-forward-round34-rvv-rerun3/noncausal/03422ce104de44a55d2d8ac64f0c545e0a2c974ba0bab939df509e61fad6aa25`
  - Passed with explicit `vfredmax.vs` / `vfredosum.vs`.

## Findings
- Round 34 removed the preserved broad helper skips from the sanctioned path.
  The no-`zfh` wrapper no longer preserves the Round 32 `callerRa + 0xccul`
  whole-block skip, and the generated fallback no longer preserves the Round 34
  `callerRa + 0x28ul` second-cluster collapse.
- That did not recover the sanctioned rerun, but it did replace the stale
  helper-entry stop with a real vector-store edge. The fresh rerun3 host replay
  now stops at `env->pc = 0x15b06`, the first `vse32.v v8, (s4)` in the
  post-`0x1585e` next-head vector store block.
- Honest RVV proof did not regress. The fresh rerun3 noncausal leaf still
  passes `scripts/verify_flashattn_rvv_kernel.py` with explicit
  `vfredmax.vs` / `vfredosum.vs`.
- Round 34 is still not accepted-matrix completion. The fresh root
  `artifacts/flashattn-forward-round34-rvv-rerun3/` still emits only
  `noncausal/` and still has no root `summary.json`.

## Remaining Items
- The sanctioned width-4 public vector rerun still does not emit `causal/` or
  root `summary.json` on the fresh Round 34 path.
- The next mainline step should stay on the fresh Round 34 noncausal leaf
  `artifacts/flashattn-forward-round34-rvv-rerun3/noncausal/03422ce104de44a55d2d8ac64f0c545e0a2c974ba0bab939df509e61fad6aa25`
  and the new host-side guest crash at `env->pc = 0x15b06`, not the old
  wrapper / bits-helper entries.
- AC-5 hardening and the official AC-6 / AC-7 partition / rejection artifacts
  remain required plan work and were not implemented this round.

## BitLesson Delta
- Action: none
- Lesson ID(s): NONE
- Notes: Both required `bitlesson-selector` invocations exited successfully but
  returned only the literal placeholder template output, so there were still no
  usable lesson IDs for this round.
