# Round 36 Summary

## Work Completed
- Finished the AC-5 failure-artifact contract in
  `scripts/run_flashattn_forward_acceptance.py`. The acceptance driver now:
  serializes non-finite metrics through strict-JSON-safe normalization,
  materializes case-local `validation.json` from both the success and exception
  paths, and records a root-level `completed` boolean in `summary.json`.
- Added focused AC-5 regression coverage in
  `tests/test_run_flashattn_forward_acceptance.py`, including an end-to-end
  `main()` exception-path test that verifies case-local failure artifacts are
  written and the root summary remains machine-readable.
- Instrumented the surviving rerun5 rewrite sites in
  `triton-ascend/third_party/ascend/backend/cpu_driver.py` and
  `triton-ascend/third_party/ascend/backend/riscv_guest_fp16_wrappers.S`.
  The generated launcher now logs direct-arm frame/scratch state,
  `next-head-malloc-rewrite` pre/post slot values, and wraps the final store
  rewrite with `__triton_trace_next_head_store_rewrite_pre/post`.
- Forced a fresh launcher rebuild by bumping
  `qemu_launcher_version` to `explicit-hivm-abi-v18` in
  `triton-ascend/third_party/ascend/backend/compiler.py`.
- Captured a fresh sanctioned rerun under
  `artifacts/flashattn-forward-round36-rvv-rerun1/`. The new root proves that
  the AC-5 failure contract now works on real exception paths:
  `summary.json` is strict-JSON-safe, `causal/validation.json` exists even
  though the causal case crashed, and the script still exits non-zero.
- The same fresh rerun also re-anchored the mainline blocker. The new
  `__triton_trace_next_head_store_rewrite_pre/post` helpers are present in the
  fresh causal ELF and have live callsites in `kernel.disasm`, but none of the
  new rewrite-site trace strings fire before the causal crash. That means the
  live causal path has diverged ahead of the old rerun5 rewrite sites instead
  of still flowing through them.

## Files Changed
- `scripts/run_flashattn_forward_acceptance.py`
- `tests/test_run_flashattn_forward_acceptance.py`
- `triton-ascend/third_party/ascend/backend/cpu_driver.py`
- `triton-ascend/third_party/ascend/backend/riscv_guest_fp16_wrappers.S`
- `triton-ascend/third_party/ascend/backend/compiler.py`
- `triton-ascend/python/test/unit/runtime/test_driver.py`
- `.humanize/rlcr/2026-04-09_00-07-11/goal-tracker.md`
- `.humanize/rlcr/2026-04-09_00-07-11/round-36-contract.md`
- `.humanize/rlcr/2026-04-09_00-07-11/round-36-summary.md`

## Validation
- `python -m py_compile scripts/run_flashattn_forward_acceptance.py tests/test_run_flashattn_forward_acceptance.py`
  -> passed
- `pytest -q tests/test_run_flashattn_forward_acceptance.py`
  -> `7 passed in 1.58s`
- `python -m py_compile triton-ascend/third_party/ascend/backend/cpu_driver.py triton-ascend/third_party/ascend/backend/compiler.py triton-ascend/python/test/unit/runtime/test_driver.py`
  -> passed
- `pytest -q triton-ascend/python/test/unit/runtime/test_driver.py -k 'guest_malloc_return_site_rewrite or guest_memref_copy_repair or llvm_path_falls_back_to_standalone_install or hivm_handoff_forwards_riscv_target_options or riscv_guest_helper_sources_gate_on_zfh or riscv_guest_fp16_wrappers_use_register_moves or no_zfh_guest_runner_uses_external_fp16_helpers or explicit_guest_memref_copy_trace_reads_live_regs_and_rewrites_repaired_strides'`
  -> `10 passed, 8 deselected`
- `python scripts/run_flashattn_forward_acceptance.py --artifact-dir artifacts/flashattn-forward-round36-rvv-rerun1 --guest-trace --target-features '+m,+a,+f,+d,+c,+v,+zvl512b' --riscv-vectorize-width 4`
  -> exit `1` with deterministic failure artifacts
- `artifacts/flashattn-forward-round36-rvv-rerun1/summary.json`
  -> `completed_cases = 1`, `completed = false`, noncausal
  `max_abs_err = 21.546875`, `max_rel_err = "Infinity"`, causal case-local
  `validation.json` present with `max_abs_err = null`, `max_rel_err = null`
- `artifacts/flashattn-forward-round36-rvv-rerun1/causal/d0d3cad186673eec847b2996fc9731ab6314853fb3b6ff94031c9495e9063608/kernel.disasm`
  -> contains `__triton_trace_next_head_store_rewrite_pre/post` plus callsites
  at `0x18862`, `0x18892`, `0x188b8`, and `0x188de`
- `artifacts/flashattn-forward-round36-rvv-rerun1/causal/d0d3cad186673eec847b2996fc9731ab6314853fb3b6ff94031c9495e9063608/partition0_qemu_stderr.txt`
  -> does not contain `TRACE next-head-store-rewrite-*`,
  `TRACE next-head-direct-arm`, or `TRACE next-head-malloc-rewrite` before the
  crash

## Remaining Items
- Mainline AC-2 / AC-3 is still open. Round 36 proves the current live causal
  crash no longer passes through the surviving rerun5 rewrite sites, so the
  next round must re-anchor on the fresh causal edge rather than keep mutating
  the old address-specific bypasses.
- AC-6 / AC-7 remain unfinished required plan work. The public runtime still
  uses one shared partition axis, original launch grids, and raw exceptions
  instead of worker-local `partition_plan.json` plus deterministic
  `partition_rejection.json`.
- Full `pytest -q triton-ascend/python/test/unit/runtime/test_driver.py` is
  still not green and remains queued validation debt.

## BitLesson Delta
- Action: none
- Lesson ID(s): NONE
- Notes: `bitlesson-selector` only returned the template placeholder output
  this round, and no reusable solved pattern was completed strongly enough to
  justify adding a new project-specific lesson entry yet.
