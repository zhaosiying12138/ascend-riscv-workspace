# Round 37 Contract

## Mainline Objective

Finish the checked-in official partition/rejection runtime path so the public
FlashAttention launcher emits worker-local partition metadata and deterministic
`partition_rejection.json` artifacts instead of the current shared-axis /
raw-exception behavior.

## Target ACs

- AC-6: The backend/runtime exposes concrete partition metadata, worker-local
  launch geometry, and executable multi-instance schedule information on the
  official path.
- AC-7: Unsupported partition graphs are rejected deterministically with
  explicit artifacts instead of being silently accepted or failing by raw
  exception.

## Blocking Issues

- `triton-ascend/third_party/ascend/backend/cpu_driver.py` still resolves one
  shared partition axis for every selected tensor, which is incompatible with
  the official FlashAttention forward argument shapes and prevents emitting a
  meaningful worker-local `partition_plan.json`.
- The current runtime still launches every worker with the original `gridY`
  and original scalar metadata, so even accepted partition plans are not yet
  reflected in the actual worker launch geometry.
- Unsupported partition inputs still raise directly instead of first writing
  `partition_rejection.json`, which blocks deterministic AC-7 delivery and
  reviewable failure artifacts.

## Queued Out Of Scope

- AC-2 / AC-3 semantic-debug work on the fresh `v18` causal frontier remains
  required, but it is out of scope for this round unless a partition-runtime
  change directly regresses the current public rerun or RVV proof.
- Full-module
  `pytest -q triton-ascend/python/test/unit/runtime/test_driver.py` cleanup
  remains queued unless one of those failures is touched by the partition work.
- Replay-tool generalization beyond `partition0` remains queued unless the new
  partition artifacts make it immediately necessary.

## Success Criteria

- The checked-in runtime computes per-argument partition metadata from the live
  tensors / descriptors, derives worker-local slice ranges plus local `nheads`
  and `gridY`, and writes those details into `partition_plan.json`.
- Unsupported partition arg names, scalar or invalid axes, dependency cycles,
  linkage/type mismatches, and other non-executable partition states first emit
  `partition_rejection.json` before raising.
- Focused runtime tests cover worker-local partition planning and deterministic
  rejection artifacts.
- A fresh official launcher exercise emits either a valid worker-local
  `partition_plan.json` or a deterministic `partition_rejection.json` under a
  fresh `artifacts/flashattn-forward-round37-*` root.
