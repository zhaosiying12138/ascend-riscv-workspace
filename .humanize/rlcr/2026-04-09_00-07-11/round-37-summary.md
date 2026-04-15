# Round 37 Summary

## Work Completed
- Implemented the checked-in AC-6 / AC-7 partition runtime path in
  `triton-ascend/third_party/ascend/backend/cpu_driver.py`. The runtime now:
  resolves per-argument partition axes from live tensor ranks plus
  `arg_descriptors`, computes worker-local slice ranges, local `nheads`, and
  local `gridY`, validates dependency/linkage graphs through
  `PartitionRejectionError`, and emits either `partition_plan.json` or
  `partition_rejection.json` through `_emit_runtime_artifact(...)`.
- Replaced raw partition failures with deterministic rejection artifacts for
  unknown arg names, invalid arg indices, scalar or invalid partition axes,
  missing partition tensors, dependency cycles, invalid dependency endpoints,
  invalid linkage partitions/args, non-tensor linkages, and linkage shape
  mismatches.
- Added focused runtime coverage in
  `triton-ascend/python/test/unit/runtime/test_driver.py` for:
  per-argument head-axis partition planning, worker-local `gridY`,
  `partition_rejection.json` emission on unknown arg names, and
  deterministic rejection on dependency cycles.
- Fixed the no-guest-trace helper symbol contract in generated guest runner
  source. `triton-ascend/third_party/ascend/backend/cpu_driver.py` now emits
  no-op definitions for `traceNextHeadPostBypassResumeRa` and
  `__triton_trace_next_head_store_rewrite_{pre,post}` when guest trace is
  disabled, so the official public entrypoint can link the external FP16
  wrapper path even without `--guest-trace`.
- Captured a fresh official worker-local partition artifact under
  `artifacts/flashattn-forward-round37-partition-rerun2/`. Both accepted
  cases now emit case-local `partition_plan.json` files whose workers record:
  `Q/K/V/Out` on head axis `2`, `Lse/TMP` on head axis `1`,
  `local_nheads = 1`, and `launch_grid = [1, 1, 1]`.
- Captured a fresh official rejection artifact under
  `artifacts/flashattn-forward-round37-partition-rejection-rerun1/`.
  Deliberately invalid `partition_arg_names = ["Missing"]` now produces
  deterministic case-local `partition_rejection.json` files with code
  `unknown_partition_arg_names` on both accepted cases instead of raw runtime
  exceptions with no artifact trail.

## Files Changed
- `triton-ascend/third_party/ascend/backend/cpu_driver.py`
- `triton-ascend/python/test/unit/runtime/test_driver.py`
- `.humanize/rlcr/2026-04-09_00-07-11/goal-tracker.md`
- `.humanize/rlcr/2026-04-09_00-07-11/round-37-contract.md`
- `.humanize/rlcr/2026-04-09_00-07-11/round-37-summary.md`

## Validation
- `python -m py_compile triton-ascend/third_party/ascend/backend/cpu_driver.py triton-ascend/python/test/unit/runtime/test_driver.py`
  -> passed
- `pytest -q triton-ascend/python/test/unit/runtime/test_driver.py -k 'partition_plan_uses_per_argument_axes_and_local_grid_y or partition_rejection_artifact_is_emitted_before_raise or partition_dependency_cycle_emits_rejection_artifact or no_zfh_guest_runner_uses_external_fp16_helpers'`
  -> `4 passed, 17 deselected`
- `pytest -q triton-ascend/python/test/unit/runtime/test_driver.py -k 'partition_plan_uses_per_argument_axes_and_local_grid_y or partition_rejection_artifact_is_emitted_before_raise or partition_dependency_cycle_emits_rejection_artifact or no_zfh_guest_runner_uses_external_fp16_helpers or explicit_guest_memref_copy_trace_reads_live_regs_and_rewrites_repaired_strides or riscv_guest_fp16_wrappers_use_register_moves or riscv_guest_helper_sources_gate_on_zfh'`
  -> `7 passed, 14 deselected`
- `pytest -q tests/test_run_flashattn_forward_acceptance.py`
  -> `7 passed`
- `python scripts/run_flashattn_forward_acceptance.py --artifact-dir artifacts/flashattn-forward-round37-partition-rerun2 --partition-workers 2 --partition-arg-names '["Q","K","V","Out","Lse","TMP"]' --target-features '+m,+a,+f,+d,+c,+v,+zvl512b' --riscv-vectorize-width 4`
  -> exit `1` with completed official root and case-local `partition_plan.json`
- `artifacts/flashattn-forward-round37-partition-rerun2/summary.json`
  -> `completed_cases = 2`, `completed = true`, `pass = false`; both cases
  completed and each leaf records worker-local `partition_plan.json`
- `artifacts/flashattn-forward-round37-partition-rerun2/noncausal/7bba36507bf42252f0b07c8678713a2dec72dea16a2bdd30de229278292884d2/partition_plan.json`
  and
  `artifacts/flashattn-forward-round37-partition-rerun2/causal/31f810f60700103720e122b04e7074765119e5c59ae064b37b747df6893d8db6/partition_plan.json`
  -> `partition_count = 2`, worker-local `launch_grid = [1, 1, 1]`,
  `local_nheads = 1`, `Q/Out axis = 2`, `Lse/TMP axis = 1`
- `python scripts/run_flashattn_forward_acceptance.py --artifact-dir artifacts/flashattn-forward-round37-partition-rejection-rerun1 --partition-workers 2 --partition-arg-names '["Missing"]' --target-features '+m,+a,+f,+d,+c,+v,+zvl512b' --riscv-vectorize-width 4`
  -> exit `1` with deterministic rejection artifacts on both accepted cases
- `artifacts/flashattn-forward-round37-partition-rejection-rerun1/{noncausal,causal}/*/partition_rejection.json`
  -> `code = "unknown_partition_arg_names"` on both cases

## Remaining Items
- Mainline AC-2 / AC-3 remains open. Round 37 did not change the semantic
  blocker: the public accepted-matrix root still completes with numerically
  wrong outputs on the valid worker-local partition path.
- AC-6 / AC-7 now have checked-in official-path implementation plus fresh
  public artifacts, but the tracker intentionally leaves that task active
  until the next review confirms closure instead of finding a remaining
  plan-level gap.
- Full `pytest -q triton-ascend/python/test/unit/runtime/test_driver.py`
  remains queued validation debt; the known five unrelated failures were not
  touched this round.

## BitLesson Delta
- Action: none
- Lesson ID(s): NONE
- Notes: `bitlesson-selector` again returned only the template placeholder
  output this round, so there was no concrete lesson identifier to apply or
  record.
