# Round 23 Summary

## Work Completed
- Kept the mainline on AC-2 / AC-3 and continued debugging the sanctioned width-4 public vector rerun on the checked-in explicit guest path instead of pivoting to queued partition work.
- Replaced the old explicit-guest `memrefCopy` stride densification heuristic in `triton-ascend/third_party/ascend/backend/cpu_driver.py` with allocation-span-checked repair. The guest now:
  - registers every anonymous buffer returned by `load_arg_buffer` / `malloc`;
  - computes the required destination span from sizes, strides, element size, and data offset;
  - repairs only non-positive destination strides or layouts that would overrun the registered allocation;
  - preserves legal strided destinations that fit their buffers.
- Added focused runtime coverage in `triton-ascend/python/test/unit/runtime/test_driver.py` for the three traced descriptor classes:
  - the corrupt public-path descriptor with huge positive garbage strides;
  - a valid `128x64` strided destination that must be preserved;
  - the earlier overflowing doubled-stride positive descriptor.
- Continued the sanctioned public reruns with fresh artifacts under `artifacts/flashattn-forward-round23-rvv-trace{1,2,3,4}/noncausal/...`. These reruns showed three concrete facts:
  - the legal strided Out copy is now preserved instead of being silently densified;
  - the old TLS-adjacent stop was synthetic and could be pushed away by enlarging fake TLS from `64 KiB` to `128 KiB` and then `256 KiB`;
  - after the `256 KiB` fake TLS change, the live crash moved again and now lands later, immediately after a fresh second-head `malloc size=65600`, not at the old `arg4`-adjacent/TLS-adjacent location.
- Verified that none of the runtime changes regressed the Round 21 RVV reduction repair. The fresh trace4 artifact still passes `scripts/verify_flashattn_rvv_kernel.py` with explicit `vfredmax.vs` / `vfredosum.vs` reduction evidence.

## Files Changed
- `.humanize/rlcr/2026-04-09_00-07-11/goal-tracker.md`
- `.humanize/rlcr/2026-04-09_00-07-11/round-23-contract.md`
- `.humanize/rlcr/2026-04-09_00-07-11/round-23-summary.md`
- `triton-ascend/python/test/unit/runtime/test_driver.py`
- `triton-ascend/third_party/ascend/backend/cpu_driver.py`

## Validation
- `python -m py_compile triton-ascend/third_party/ascend/backend/cpu_driver.py triton-ascend/python/triton/backends/ascend/cpu_driver.py triton-ascend/python/test/unit/runtime/test_driver.py`
  - Passed after the allocation-span repair helpers, focused tests, and later fake-TLS tracing updates.
- `pytest -q triton-ascend/python/test/unit/runtime/test_driver.py -k 'guest_memref_copy_repair'`
  - Passed: `3 passed, 10 deselected`.
- `python scripts/run_flashattn_forward_acceptance.py --artifact-dir artifacts/flashattn-forward-round23-rvv-trace1 --guest-trace --target-features '+m,+a,+f,+d,+c,+v,+zvl512b' --riscv-vectorize-width 4`
  - Still failed in `noncausal`, but the fresh trace confirmed that valid `128x64` destinations are no longer blindly densified and that the traced garbage-stride descriptor is repaired from an actual allocation-span overrun.
- `python scripts/run_flashattn_forward_acceptance.py --artifact-dir artifacts/flashattn-forward-round23-rvv-trace2 --guest-trace --target-features '+m,+a,+f,+d,+c,+v,+zvl512b' --riscv-vectorize-width 4`
  - Still failed in `noncausal`; sanctioned replay with `-strace` showed the stop still sat above the old `64 KiB` fake TLS region (`si_addr = fake_tp + 0x8ffc` on that run).
- `python scripts/run_flashattn_forward_acceptance.py --artifact-dir artifacts/flashattn-forward-round23-rvv-trace3 --guest-trace --target-features '+m,+a,+f,+d,+c,+v,+zvl512b' --riscv-vectorize-width 4`
  - Still failed in `noncausal`, but after the `128 KiB` fake TLS change the trace preserved the legal Out copy (`allocSize=32768 required=32640`) and moved the stop away from the earlier `tp + 0x8ffc` pattern.
- `python scripts/run_flashattn_forward_acceptance.py --artifact-dir artifacts/flashattn-forward-round23-rvv-trace4 --guest-trace --target-features '+m,+a,+f,+d,+c,+v,+zvl512b' --riscv-vectorize-width 4`
  - Still failed in `noncausal`, but with `TRACE fake-tls-base=` / `TRACE fake-tp=` added to the guest it proved the `256 KiB` fake TLS change pushed the old TLS-adjacent stop away again.
- `python scripts/replay_qemu_artifact.py --artifact-dir artifacts/flashattn-forward-round23-rvv-trace4/noncausal/e2d17babaa51c0e4c2fa86bf30474dce0b8ebedb74cd3a095add04c75c7ca55a --timeout 10 --extra-qemu-arg=-strace`
  - Reproduced the latest failure on the sanctioned replay path. `strace` now shows the crash at `si_addr = 0x00007f47b20e2ffc`, immediately after a fresh `malloc size=65600` at `base = 0x00007f47b2064000`, while the fake TLS mapping is at `base = 0x00007f47b343d000 size = 262144`. That makes the current live stop a later scratch-region failure rather than the old TLS-adjacent stop.
- `python scripts/verify_flashattn_rvv_kernel.py --artifact-dir artifacts/flashattn-forward-round23-rvv-trace4/noncausal/e2d17babaa51c0e4c2fa86bf30474dce0b8ebedb74cd3a095add04c75c7ca55a`
  - Passed with `has_reduction=true`, `reduction_match_count=2`, explicit `vfredmax.vs` / `vfredosum.vs`, and `pass=true`.

## Remaining Items
- AC-2 remains partial. The sanctioned public vector path keeps the repaired reduction evidence on fresh noncausal artifacts, but the rerun still stops during `noncausal`, so there is still no fresh `causal/` directory and no root `summary.json` for the vector workflow.
- AC-3 remains blocked only by runtime completion of that public vector rerun, not by reduction loss or by the old blanket stride rewrite. The live blocker is now the later second-head crash that occurs immediately after a fresh `65600`-byte scratch allocation in trace4.
- AC-6 / AC-7 remain queued and unchanged; no official partition or rejection artifact landed this round.

## BitLesson Delta
- Action: none
- Lesson ID(s): NONE
- Notes: `bitlesson-selector` timed out during Round 23 re-anchor, so there was no usable lesson selection or concrete BitLesson delta to record.
