# Round 38 Contract

## Mainline Objective

Close the remaining official partition/rejection validation gaps so malformed
or unschedulable dependency/linkage graphs are rejected deterministically and
ordered inter-partition handoff is validated on the checked-in runtime path.

## Target ACs

- AC-6: The backend/runtime exposes safe worker-local partition execution and
  concrete dependency-handoff semantics on the official path.
- AC-7: Unsupported partition graphs are rejected deterministically with
  explicit artifacts instead of silently no-oping or leaking raw exceptions.

## Blocking Issues

- `triton-ascend/third_party/ascend/backend/cpu_driver.py` still accepts
  malformed dependency/linkage JSON records, which can leak raw
  `ValueError` / `KeyError` before `partition_rejection.json` is emitted.
- The current linkage path does not validate schedulability against the
  computed execution waves, so same-wave or reverse-order linkages can be
  accepted and then silently no-op.
- Negative linkage argument indices still flow through Python indexing instead
  of being rejected as invalid partition metadata.

## Queued Out Of Scope

- AC-2 / AC-3 semantic repair on the fresh `v18` causal frontier remains the
  next mainline after AC-6 / AC-7 closure, but it is out of scope for this
  round unless the partition/runtime fixes directly regress the current public
  rerun or RVV proof.
- Full-module
  `pytest -q triton-ascend/python/test/unit/runtime/test_driver.py` cleanup
  remains queued unless one of those failures is touched by the partition work.
- Replay-tool generalization beyond `partition0` remains queued unless the new
  partition validation requires it immediately.

## Success Criteria

- Dependency and linkage JSON records are normalized into validated canonical
  forms before worker metadata is built, and every structural error routes
  through `PartitionRejectionError` plus case-local `partition_rejection.json`.
- Same-wave, self, reverse, malformed, or negative-index linkage cases are
  rejected deterministically, while an ordered linkage handoff is covered by a
  focused launcher test.
- A fresh official artifact exercise proves the checked-in runtime emits either
  a valid ordered `partition_plan.json` or a deterministic
  `partition_rejection.json` under a fresh
  `artifacts/flashattn-forward-round38-*` root.
