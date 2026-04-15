# Round 28 Contract

## Mainline Objective

Repair the concrete post-`0x15f24` second-head small-allocation / `dealloc_helper`
handoff on the sanctioned width-4 public vector path so the official rerun
advances past the current `noncausal` stop without regressing the honest RVV
reduction proof.

## Target ACs

- AC-2: Preserve the vector-friendly official lowering/runtime path while
  carrying the sanctioned public rerun past the current post-`0x15f24` stop.
- AC-3: Keep the regenerated noncausal hotspot on the honest RVV proof path
  while the sanctioned rerun is pushed through to a complete accepted-matrix
  artifact root.

## Blocking Issues

- The current sanctioned baseline
  `artifacts/flashattn-forward-round27-rvv-rerun2/noncausal/b1e3910bfa05dc557b79c66fbc08998b7f18ec7525ed8e8869ce5b211b982c80`
  still stops in `noncausal` after the clean `0x15f24` `memrefCopy`, inside the
  later `0x15f6a/0x15f72/0x15f7a/0x15fbc/0x15fc0` small-allocation cluster and
  stack-built `dealloc_helper` setup.
- Round 27 tracing proved the later second-head `memrefCopy` itself is already
  clean, but it still does not dump the stack-built descriptor payload handed to
  `dealloc_helper` or the byte-state read back immediately after the helper
  returns.

## Queued Out Of Scope

- AC-5 acceptance hardening: explicit tolerance thresholds, deterministic
  pass/fail status, and non-sticky `TRITON_QEMU_GUEST_TRACE`.
- AC-6 / AC-7 official partition metadata, local `gridY` / `nheads`,
  `partition_plan.json`, and `partition_rejection.json`.
- Full module-level `pytest -q triton-ascend/python/test/unit/runtime/test_driver.py`
  cleanup unless it becomes necessary to keep the new post-`0x15f24` runtime
  trace/fix path stable.

## Success Criteria

- Guest tracing or a direct repair records the stack-built descriptor / flag
  bytes handed into `dealloc_helper` and the corresponding state immediately
  after the helper returns on the sanctioned public path.
- One checked-in runtime fix addresses the concrete post-`0x15f24` corruption or
  QEMU-triggering pattern revealed by that evidence.
- A fresh rerun under `artifacts/flashattn-forward-round28-*` advances strictly
  beyond the Round 27 stop and emits `noncausal/`, `causal/`, and root
  `summary.json`.
- `python scripts/verify_flashattn_rvv_kernel.py --artifact-dir <fresh noncausal leaf>`
  still reports honest RVV reduction evidence on the regenerated noncausal
  artifact.
