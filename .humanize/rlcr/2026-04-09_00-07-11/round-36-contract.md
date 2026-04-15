# Round 36 Contract

## Mainline Objective

Turn the recovered whole public rerun root under
`artifacts/flashattn-forward-round35-rvv-rerun5/` into a trustworthy official
baseline by completing the AC-5 failure-artifact contract and instrumenting
the first surviving semantic corruption on the sanctioned width-4 public vector
path without adding any new broad resume skips.

## Target ACs

- AC-2: Keep the recovered whole public vector root on the honest RVV path
  while localizing the first remaining semantic corruption on the fresh rerun5
  baseline instead of re-opening the old crash-only frontier.
- AC-5: Finish the checked-in acceptance gate so both success and failure paths
  emit deterministic per-case artifacts, strict-JSON-safe root artifacts, and
  non-zero exit on threshold breach or incomplete roots.

## Blocking Issues

- The fresh whole root
  `artifacts/flashattn-forward-round35-rvv-rerun5/summary.json` now proves the
  mainline blocker is correctness, not reachability: both accepted cases still
  fail with `pass=false`, large `max_abs_err`, and non-finite relative error.
- The current AC-5 gate is still incomplete on failure paths because
  case-local `validation.json` files are not guaranteed to materialize from the
  exception path and the root artifacts still serialize raw non-finite metrics,
  which blocks treating rerun5 as a trustworthy official baseline.
- The surviving address-specific rewrite sites in
  `triton-ascend/third_party/ascend/backend/cpu_driver.py` and
  `triton-ascend/third_party/ascend/backend/riscv_guest_fp16_wrappers.S` still
  lack pre/post rewrite trace evidence on the rerun5 baseline, so the next
  semantic fix would still be guesswork without one more round of exact-edge
  instrumentation.

## Queued Out Of Scope

- AC-6 / AC-7 partition metadata, worker-local launch geometry, and
  deterministic `partition_rejection.json` remain required plan work, but they
  are explicitly queued for this round because the immediate objective is to
  make rerun5 a trustworthy semantic/debug baseline before expanding the
  official runtime surface further.
- Full module-level
  `pytest -q triton-ascend/python/test/unit/runtime/test_driver.py` cleanup and
  behavior-level no-`zfh` launcher coverage remain queued unless one of those
  failures directly blocks the rerun5 semantic instrumentation or the AC-5
  gate tests.

## Success Criteria

- The surviving rewrite sites log enough pre/post frame-slot state, rewritten
- resume addresses, and live scratch register values on a fresh
  `artifacts/flashattn-forward-round36-*` rerun to identify the first corrupt
  write on the rerun5-derived noncausal path without restoring the removed
  broad helper skips.
- `scripts/run_flashattn_forward_acceptance.py` always materializes
  case-local `validation.json` on both success and exception paths, emits
  strict-JSON-safe metrics and a root-level `completed` boolean, and exits
  non-zero on threshold breach or incomplete roots.
- Focused tests cover the new AC-5 failure path and pass locally.
- A fresh sanctioned rerun preserves honest RVV reduction proof on the
  regenerated noncausal leaf and produces deterministic failure artifacts even
  if the numerics are still wrong.
