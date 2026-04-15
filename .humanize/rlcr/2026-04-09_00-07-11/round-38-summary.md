# Round 38 Summary

## Work Completed
- Closed the three concrete Round 37 review gaps in
  `triton-ascend/third_party/ascend/backend/cpu_driver.py`:
  dependency records are now normalized into canonical 2-element non-negative
  integer pairs, linkage records are now normalized into canonical required
  non-negative integer fields, and malformed structural cases now route
  through `PartitionRejectionError` instead of leaking raw `ValueError` /
  `KeyError`.
- Added schedulability validation against the computed dependency waves.
  Self-linkage, same-wave linkage, and reverse-order linkage now reject
  before launch; only producer-before-consumer handoffs are allowed to reach
  `_apply_partition_linkages(...)`.
- Fixed the launcher rejection path so malformed dependency/linkage metadata
  still emits `partition_rejection.json` even when normalization fails before
  `dependencies` / `linkages` were previously assigned.
- Added focused runtime coverage in
  `triton-ascend/python/test/unit/runtime/test_driver.py` for:
  ordered linkage copy into the consumer wave, same-wave rejection,
  reverse-wave rejection, negative linkage arg rejection, malformed dependency
  rejection, and malformed linkage rejection.
- Captured a fresh official ordered-handoff artifact under
  `artifacts/flashattn-forward-round38-partition-ordered-rerun1/`.
  Both accepted cases now emit leaf `partition_plan.json` files with
  non-empty `dependencies = [[0, 1]]` and ordered `linkages` from partition 0
  to partition 1.
- Captured a fresh official malformed-metadata rejection artifact under
  `artifacts/flashattn-forward-round38-partition-rejection-rerun1/`.
  Malformed `partition_dependencies = [[0]]` now produces deterministic
  case-local `partition_rejection.json` files with code
  `invalid_partition_dependency_record` on both accepted cases.

## Files Changed
- `triton-ascend/third_party/ascend/backend/cpu_driver.py`
- `triton-ascend/python/test/unit/runtime/test_driver.py`
- `.humanize/rlcr/2026-04-09_00-07-11/goal-tracker.md`
- `.humanize/rlcr/2026-04-09_00-07-11/round-38-contract.md`
- `.humanize/rlcr/2026-04-09_00-07-11/round-38-summary.md`

## Validation
- `python -m py_compile triton-ascend/third_party/ascend/backend/cpu_driver.py triton-ascend/python/test/unit/runtime/test_driver.py`
  -> passed
- `pytest -q triton-ascend/python/test/unit/runtime/test_driver.py -k 'partition_ordered_linkage_copies_into_consumer_wave or partition_same_wave_linkage_emits_rejection_artifact or partition_reverse_wave_linkage_emits_rejection_artifact or partition_negative_linkage_arg_emits_rejection_artifact or partition_malformed_dependency_emits_rejection_artifact or partition_malformed_linkage_emits_rejection_artifact'`
  -> `6 passed, 21 deselected`
- `pytest -q triton-ascend/python/test/unit/runtime/test_driver.py -k 'partition_plan_uses_per_argument_axes_and_local_grid_y or partition_rejection_artifact_is_emitted_before_raise or partition_dependency_cycle_emits_rejection_artifact or partition_ordered_linkage_copies_into_consumer_wave or partition_same_wave_linkage_emits_rejection_artifact or partition_reverse_wave_linkage_emits_rejection_artifact or partition_negative_linkage_arg_emits_rejection_artifact or partition_malformed_dependency_emits_rejection_artifact or partition_malformed_linkage_emits_rejection_artifact or no_zfh_guest_runner_uses_external_fp16_helpers'`
  -> `10 passed, 17 deselected`
- `python scripts/run_flashattn_forward_acceptance.py --artifact-dir artifacts/flashattn-forward-round38-partition-ordered-rerun1 --partition-workers 2 --partition-arg-names '["Q","K","V","Out","Lse","TMP"]' --partition-dependencies '[[0,1]]' --partition-linkages '[{"producer_partition":0,"consumer_partition":1,"producer_arg_index":5,"consumer_arg_index":5}]' --target-features '+m,+a,+f,+d,+c,+v,+zvl512b' --riscv-vectorize-width 4`
  -> exit `1` with completed official root and non-empty ordered
  `partition_plan.json` on both accepted cases
- `artifacts/flashattn-forward-round38-partition-ordered-rerun1/summary.json`
  -> `completed_cases = 2`, `completed = true`, `pass = false`
- `artifacts/flashattn-forward-round38-partition-ordered-rerun1/{noncausal,causal}/*/partition_plan.json`
  -> `dependencies = [[0, 1]]`, ordered `linkages` present, worker 1 records
  `dependencies = [0]`
- `python scripts/run_flashattn_forward_acceptance.py --artifact-dir artifacts/flashattn-forward-round38-partition-rejection-rerun1 --partition-workers 2 --partition-arg-names '["Q","K","V","Out","Lse","TMP"]' --partition-dependencies '[[0]]' --target-features '+m,+a,+f,+d,+c,+v,+zvl512b' --riscv-vectorize-width 4`
  -> exit `1` with deterministic malformed-dependency rejection artifacts on
  both accepted cases
- `artifacts/flashattn-forward-round38-partition-rejection-rerun1/{noncausal,causal}/*/partition_rejection.json`
  -> `code = "invalid_partition_dependency_record"` on both cases

## Remaining Items
- Mainline AC-2 / AC-3 remains open and should retake priority next round.
  The sanctioned public path still completes with semantically wrong numerics,
  and the `v18` causal frontier still needs a semantic re-anchor on the
  current ELF rather than more stale numeric-address edits.
- AC-6 / AC-7 now have code, focused tests, an official ordered-handoff plan
  artifact, and an official malformed-metadata rejection artifact. The task
  stays active only until the next review confirms closure instead of finding a
  new plan-level gap.
- Full `pytest -q triton-ascend/python/test/unit/runtime/test_driver.py`
  remains queued validation debt; the known unrelated five-test failure set was
  not touched this round.

## BitLesson Delta
- Action: none
- Lesson ID(s): NONE
- Notes: `bitlesson-selector` again returned only the template placeholder
  output this round, so there was no concrete lesson identifier to apply or
  record.
