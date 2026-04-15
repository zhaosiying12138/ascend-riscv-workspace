# Round 28 Summary

## Work Completed
- Wrote `round-28-contract.md` to keep the round scoped to the post-`0x15f24`
  second-head handoff and the sanctioned width-4 public vector rerun.
- Extended the explicit guest runtime in
  `triton-ascend/third_party/ascend/backend/cpu_driver.py` with allocation-aware
  `dealloc-pre` / `dealloc-post` tracing keyed to the `32/4/0/4/0 -> next 65600`
  size cluster, so the live `s1/s3/s4/s6/s7` payloads, pointer list, and flag
  bytes around the `dealloc_helper` handoff are now observable on the sanctioned
  public path.
- Changed zero-size guest allocations from `NULL` to non-null one-byte guest
  mappings so the empty-memref handoff in the post-`0x15f24` path no longer
  depends on `NULL` payloads.
- Guarded the new trace against non-allocation register values so post-helper
  register drift such as `s4 = 0x1` is reported honestly instead of crashing the
  guest trace itself.
- Kept focused runtime coverage green and reran the sanctioned public vector path
  three times under fresh Round 28 artifact roots.

## Files Changed
- `triton-ascend/third_party/ascend/backend/cpu_driver.py`
- `triton-ascend/python/test/unit/runtime/test_driver.py`
- `.humanize/rlcr/2026-04-09_00-07-11/goal-tracker.md`
- `.humanize/rlcr/2026-04-09_00-07-11/round-28-contract.md`
- `.humanize/rlcr/2026-04-09_00-07-11/round-28-summary.md`

## Validation
- `python -m py_compile triton-ascend/third_party/ascend/backend/cpu_driver.py triton-ascend/python/test/unit/runtime/test_driver.py`
  - Passed before and after the allocation-aware trace guard.
- `pytest -q triton-ascend/python/test/unit/runtime/test_driver.py -k 'guest_memref_copy_repair or llvm_path_falls_back_to_standalone_install or riscv_guest_helper_sources_gate_on_zfh or riscv_guest_fp16_wrappers_use_register_moves or no_zfh_guest_runner_uses_external_fp16_helpers or explicit_guest_memref_copy_trace_reads_live_regs_and_rewrites_repaired_strides'`
  - Passed twice: `8 passed, 10 deselected`.
- `python scripts/run_flashattn_forward_acceptance.py --artifact-dir artifacts/flashattn-forward-round28-rvv-rerun1 --guest-trace --target-features '+m,+a,+f,+d,+c,+v,+zvl512b' --riscv-vectorize-width 4`
  - Emitted fresh noncausal leaf `artifacts/flashattn-forward-round28-rvv-rerun1/noncausal/776abf400158abaa31811bd0e7fe3b89186105b056b2b034d2b3757d8915e50a`, but still stopped in `noncausal` with `SIGSEGV`; there is still no `causal/` directory or root `summary.json`.
- `python scripts/run_flashattn_forward_acceptance.py --artifact-dir artifacts/flashattn-forward-round28-rvv-rerun2 --guest-trace --target-features '+m,+a,+f,+d,+c,+v,+zvl512b' --riscv-vectorize-width 4`
  - Emitted fresh noncausal leaf `artifacts/flashattn-forward-round28-rvv-rerun2/noncausal/df2e91e8a64f7b2d43ec8df268201aaee4338243e643f35cda4756b1d08bdfc0`, but this rerun still let the new trace crash itself by dereferencing post-helper `s4 = 0x1`; there is still no `causal/` directory or root `summary.json`.
- `python scripts/run_flashattn_forward_acceptance.py --artifact-dir artifacts/flashattn-forward-round28-rvv-rerun3 --guest-trace --target-features '+m,+a,+f,+d,+c,+v,+zvl512b' --riscv-vectorize-width 4`
  - Emitted fresh noncausal leaf `artifacts/flashattn-forward-round28-rvv-rerun3/noncausal/ccb8fba3182610dfb0b1b5b766478ed0e70cea6ddfcaaee154d9ad964e7b1bd4`, but still stopped in `noncausal` with `SIGSEGV`; there is still no `causal/` directory or root `summary.json`.
- `python scripts/verify_flashattn_rvv_kernel.py --artifact-dir artifacts/flashattn-forward-round28-rvv-rerun3/noncausal/ccb8fba3182610dfb0b1b5b766478ed0e70cea6ddfcaaee154d9ad964e7b1bd4`
  - Passed with explicit `vfredmax.vs` / `vfredosum.vs`.

## Findings
- The new `dealloc-pre` trace on rerun3 proves that the post-`0x15f24`
  handoff enters `dealloc_helper` with a sane pointer list and sane input flags:
  `ptrs[0..3]` are real tracked allocations, `flags-in = 1/1/1/1`, and the
  output flag buffer is still `0/0/0/0` immediately before the helper call.
- The new `dealloc-post` trace on rerun3 proves that `dealloc_helper` is not
  silently writing bad output flags on the sanctioned path. Immediately after
  the helper returns, `flags-out = 1/1/1/1`, matching the unique-pointer,
  all-true input case.
- The helper handoff is therefore no longer the best live culprit. On rerun3
  control re-enters the next head after `dealloc_helper`, then the sanctioned
  path repeats the next-head `65600/32832/32832/...` allocation cluster,
  repaired dirty `memrefCopy` calls at `0x147ca` / `0x1498a`, and then stops
  later at the next-head `malloc size=65600` recurrence with caller RA
  `0x14994`.
- Zero-size guest allocations are now non-null on the sanctioned path, but that
  repair alone was not sufficient to carry the public rerun through `causal/`.

## Remaining Items
- The sanctioned width-4 public vector rerun still stops in `noncausal`; both
  `artifacts/flashattn-forward-round28-rvv-rerun{1,2,3}/` lack `causal/` and
  root `summary.json`.
- The next mainline step should stay on the later next-head recurrence after the
  proven-good `dealloc_helper` handoff, starting from
  `artifacts/flashattn-forward-round28-rvv-rerun3/noncausal/ccb8fba3182610dfb0b1b5b766478ed0e70cea6ddfcaaee154d9ad964e7b1bd4`
  and the fresh stop at caller RA `0x14994`.
- AC-5 hardening and the official AC-6 / AC-7 partition / rejection artifacts
  remain queued and untouched this round.

## BitLesson Delta
- Action: none
- Lesson ID(s): NONE
- Notes: `bitlesson-selector` again returned the placeholder template rather
  than concrete lesson IDs, so no reusable BitLesson entry was added this round.
