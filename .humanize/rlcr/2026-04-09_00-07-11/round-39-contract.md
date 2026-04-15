# Round 39 Contract

## Mainline Objective

Close the remaining AC-6 / AC-7 partition metadata hardening gaps so every
malformed worker/axis/index/dependency/linkage input on the official runtime
path rejects deterministically through `partition_rejection.json` instead of
leaking raw Python exceptions or silently degrading into the single-launch fast
path.

## Target ACs

- AC-6: The backend/runtime exposes a safe partitioned multi-instance QEMU
  mechanism with validated worker metadata and launch behavior on the official
  path.
- AC-7: Unsupported partition metadata and graphs are rejected explicitly and
  deterministically instead of silently accepted or failing out-of-band.

## Blocking Issues

- `triton-ascend/third_party/ascend/backend/cpu_driver.py` still parses
  `qemu_partition_workers`, `qemu_partition_axis`, and
  `qemu_partition_arg_indices_json` with bare `int(...)` coercions, which lets
  malformed metadata leak raw `ValueError` or silently fall back to
  single-launch behavior.
- `_emit_partition_rejection_artifact(...)` still coerces raw partition
  metadata directly, so malformed axis/worker inputs can break the rejection
  artifact path itself.
- `_coerce_partition_non_negative_int(...)` still truncates non-integral JSON
  numbers instead of rejecting them as malformed metadata.

## Queued Out Of Scope

- AC-2 / AC-3 semantic repair on the fresh `v18` causal frontier remains the
  next mainline immediately after this metadata hardening lands, but it is out
  of scope for this round unless the partition-runtime fix directly regresses
  the current public rerun or RVV proof.
- Full-module
  `pytest -q triton-ascend/python/test/unit/runtime/test_driver.py` cleanup
  remains queued unless one of those unrelated failures is touched directly by
  the metadata hardening.
- Replay-tool generalization beyond `partition0` remains queued unless the new
  artifact validation makes it immediately necessary.

## Success Criteria

- `qemu_partition_workers`, `qemu_partition_axis`, and
  `qemu_partition_arg_indices_json` are normalized through strict shared
  validation helpers that reject non-integer, non-positive, malformed, or
  non-integral numeric inputs via `PartitionRejectionError`.
- Invalid worker metadata no longer silently degrades to the single-launch fast
  path, and `_emit_partition_rejection_artifact(...)` remains resilient on the
  same malformed inputs it is reporting.
- Focused runtime tests cover non-integer worker counts, zero/negative worker
  counts, malformed arg-index metadata, malformed axis metadata, and
  non-integral numeric partition metadata.
- A fresh official artifact exercise emits either a valid partition plan or a
  deterministic rejection artifact under a fresh
  `artifacts/flashattn-forward-round39-*` root without regressing the existing
  AC-5 failure-artifact contract.
