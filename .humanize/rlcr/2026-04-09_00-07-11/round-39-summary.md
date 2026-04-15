# Round 39 Summary

## Work Completed
- Closed the remaining Round 38 review gaps in
  `triton-ascend/third_party/ascend/backend/cpu_driver.py` by replacing the
  last permissive partition-metadata coercions with strict validated paths.
  `qemu_partition_workers`, `qemu_partition_axis`,
  `qemu_partition_arg_indices_json`, and non-integral dependency/linkage
  numeric fields now reject through `PartitionRejectionError` instead of
  leaking raw `ValueError` or silently truncating to integers.
- Removed the invalid-worker escape hatch into the single-launch fast path.
  Worker counts now have to be real non-negative JSON integers, and `0` /
  negative counts reject before launch instead of silently executing a
  one-worker fallback.
- Hardened `_emit_partition_rejection_artifact(...)` so malformed
  worker/axis/index metadata no longer breaks the artifact path itself.
  Rejection artifacts now record safe parsed values when available and preserve
  raw metadata alongside `null` parsed fields when the metadata is malformed.
- Added focused runtime coverage in
  `triton-ascend/python/test/unit/runtime/test_driver.py` for:
  non-integer worker count rejection, zero/negative worker rejection without
  launch, malformed arg-index metadata, malformed axis metadata, and
  non-integral numeric dependency/linkage rejection.
- Captured a fresh official ordered-handoff artifact under
  `artifacts/flashattn-forward-round39-partition-ordered-rerun1/`.
  Both accepted cases still emit completed roots whose leaf
  `partition_plan.json` files preserve ordered `dependencies = [[0, 1]]`,
  ordered `linkages`, and worker-local `launch_grid = [1, 1, 1]`.
- Captured a fresh official malformed-metadata rejection artifact under
  `artifacts/flashattn-forward-round39-partition-rejection-rerun1/`.
  Non-integral `partition_dependencies = [[0.5, 1]]` now produces
  deterministic case-local `partition_rejection.json` files with code
  `invalid_partition_dependency_record` on both accepted cases instead of
  leaking through launch.

## Files Changed
- `triton-ascend/third_party/ascend/backend/cpu_driver.py`
- `triton-ascend/python/test/unit/runtime/test_driver.py`
- `.humanize/rlcr/2026-04-09_00-07-11/goal-tracker.md`
- `.humanize/rlcr/2026-04-09_00-07-11/round-39-contract.md`
- `.humanize/rlcr/2026-04-09_00-07-11/round-39-summary.md`

## Validation
- `python -m py_compile triton-ascend/third_party/ascend/backend/cpu_driver.py triton-ascend/python/test/unit/runtime/test_driver.py`
  -> passed
- `pytest -q triton-ascend/python/test/unit/runtime/test_driver.py -k 'partition_plan_uses_per_argument_axes_and_local_grid_y or partition_rejection_artifact_is_emitted_before_raise or partition_dependency_cycle_emits_rejection_artifact or partition_ordered_linkage_copies_into_consumer_wave or partition_same_wave_linkage_emits_rejection_artifact or partition_reverse_wave_linkage_emits_rejection_artifact or partition_negative_linkage_arg_emits_rejection_artifact or partition_malformed_dependency_emits_rejection_artifact or partition_malformed_linkage_emits_rejection_artifact or partition_non_integer_worker_emits_rejection_artifact or partition_zero_worker_emits_rejection_artifact_without_launch or partition_negative_worker_emits_rejection_artifact_without_launch or partition_malformed_arg_indices_emit_rejection_artifact or partition_malformed_axis_emits_rejection_artifact or partition_non_integral_dependency_emits_rejection_artifact or partition_non_integral_linkage_emits_rejection_artifact or no_zfh_guest_runner_uses_external_fp16_helpers'`
  -> `17 passed, 17 deselected`
- `python scripts/run_flashattn_forward_acceptance.py --artifact-dir artifacts/flashattn-forward-round39-partition-ordered-rerun1 --partition-workers 2 --partition-arg-names '["Q","K","V","Out","Lse","TMP"]' --partition-dependencies '[[0,1]]' --partition-linkages '[{"producer_partition":0,"consumer_partition":1,"producer_arg_index":5,"consumer_arg_index":5}]' --target-features '+m,+a,+f,+d,+c,+v,+zvl512b' --riscv-vectorize-width 4`
  -> exit `1` with completed official root and worker-local ordered
  `partition_plan.json` on both accepted cases
- `artifacts/flashattn-forward-round39-partition-ordered-rerun1/summary.json`
  -> `completed_cases = 2`, `completed = true`, `pass = false`
- `artifacts/flashattn-forward-round39-partition-ordered-rerun1/{noncausal,causal}/*/partition_plan.json`
  -> `dependencies = [[0, 1]]`, ordered `linkages` present, worker 1 records
  `dependencies = [0]`, worker-local `launch_grid = [1, 1, 1]`
- `python scripts/run_flashattn_forward_acceptance.py --artifact-dir artifacts/flashattn-forward-round39-partition-rejection-rerun1 --partition-workers 2 --partition-arg-names '["Q","K","V","Out","Lse","TMP"]' --partition-dependencies '[[0.5,1]]' --target-features '+m,+a,+f,+d,+c,+v,+zvl512b' --riscv-vectorize-width 4`
  -> exit `1` with deterministic malformed-metadata rejection artifacts on
  both accepted cases
- `artifacts/flashattn-forward-round39-partition-rejection-rerun1/{noncausal,causal}/*/partition_rejection.json`
  -> `code = "invalid_partition_dependency_record"` and
  `details.field = "producer_partition"` on both cases

## Remaining Items
- Mainline AC-2 / AC-3 should retake priority next round. The official
  ordered partition root now completes cleanly again, but numerics remain
  wrong (`max_abs_err = 18.234375 / 18.953125`, `max_rel_err = 49344.0 /
  39488.0`), so the next loop should return to semantic re-anchoring on the
  current `v18` ELF rather than doing more partition-only hardening.
- AC-6 / AC-7 now have checked-in official-path implementation, ordered
  handoff evidence, malformed dependency/linkage rejection, and malformed
  worker/axis/index/non-integral metadata rejection. The task stays active
  only until the next review confirms closure instead of finding another
  metadata escape hatch.
- Full `pytest -q triton-ascend/python/test/unit/runtime/test_driver.py`
  remains queued validation debt; the known unrelated failure set was not
  touched this round.

## BitLesson Delta
- Action: none
- Lesson ID(s): NONE
- Notes: `bitlesson-selector` again returned only the template placeholder
  output this round, so there was no concrete lesson identifier to apply or
  record.
