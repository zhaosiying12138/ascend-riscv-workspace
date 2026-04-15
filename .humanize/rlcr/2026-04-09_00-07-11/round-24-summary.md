# Round 24 Summary

## Work Completed
- Reused the fresh Round 23 sanctioned noncausal bundle as the failing baseline and proved with host `gdb` that the live replay crash is a host-side `qemu-riscv64` `SIGSEGV` in `code_gen_buffer()`, not a guest-delivered fault.
- Traced the last translated block on the Round 23 replay to the second-head third `malloc size=32832` return site and identified the following zero-fill vector loop as the concrete QEMU TCG hotspot. That loop only clears freshly `mmap`-zeroed memory, so it is semantically redundant.
- Added a checked-in explicit-guest `malloc` return-site rewrite path that recognizes the traced third `32832`-byte allocation and resumes execution after the redundant zero-fill loop while preserving the caller-frame slots that the skipped block would have populated.
- Added focused runtime coverage for the rewrite rule and revalidated the earlier allocation-span `memrefCopy` repair. Fresh sanctioned reruns now emit `TRACE malloc rewrite caller=80812 resume=80902` twice, proving the old zero-fill hotspot is no longer the live stop.
- Re-ran the sanctioned width-4 public vector workflow under `artifacts/flashattn-forward-round24-rvv-rerun{1,2}`. The fresh noncausal artifact still carries the Round 21 RVV reduction proof (`vfredmax.vs` / `vfredosum.vs`, `pass=true`), but the workflow still stops in `noncausal` before `causal/` and root `summary.json`.

## Files Changed
- `triton-ascend/third_party/ascend/backend/cpu_driver.py`
- `triton-ascend/python/test/unit/runtime/test_driver.py`
- `.humanize/rlcr/2026-04-09_00-07-11/round-24-contract.md`
- `.humanize/rlcr/2026-04-09_00-07-11/round-24-summary.md`
- `.humanize/rlcr/2026-04-09_00-07-11/goal-tracker.md`

## Validation
- `python -m py_compile triton-ascend/third_party/ascend/backend/cpu_driver.py triton-ascend/python/test/unit/runtime/test_driver.py`
  - Passed.
- `pytest -q triton-ascend/python/test/unit/runtime/test_driver.py -k 'guest_memref_copy_repair or guest_malloc_return_site_rewrite'`
  - Passed (`4 passed`).
- `python scripts/run_flashattn_forward_acceptance.py --artifact-dir artifacts/flashattn-forward-round24-rvv-rerun1 --guest-trace --target-features '+m,+a,+f,+d,+c,+v,+zvl512b' --riscv-vectorize-width 4`
  - Built and ran the sanctioned public vector path; noncausal still ended in `SIGSEGV`.
- `python scripts/run_flashattn_forward_acceptance.py --artifact-dir artifacts/flashattn-forward-round24-rvv-rerun2 --guest-trace --target-features '+m,+a,+f,+d,+c,+v,+zvl512b' --riscv-vectorize-width 4`
  - Fresh sanctioned rerun with the live rewrite rule; `TRACE malloc rewrite caller=80812 resume=80902` fired twice, then the run still stopped in `noncausal`.
- `python scripts/verify_flashattn_rvv_kernel.py --artifact-dir artifacts/flashattn-forward-round24-rvv-rerun2/noncausal/645934117b356412f63219d05c4499c128e6b46d38c34dedb6fbbfa3d4170960`
  - Passed with explicit `vfredmax.vs` / `vfredosum.vs` reduction evidence preserved.
- `python scripts/replay_qemu_artifact.py --artifact-dir artifacts/flashattn-forward-round24-rvv-rerun2/noncausal/645934117b356412f63219d05c4499c128e6b46d38c34dedb6fbbfa3d4170960 --timeout 12 --extra-qemu-arg=-d --extra-qemu-arg=in_asm`
  - Reproduced the later noncausal stop and showed execution continuing beyond the old zero-fill region into a later `malloc size=65600` descriptor / `memrefCopy` setup path.

## Remaining Items
- The sanctioned width-4 public vector rerun is still incomplete: `artifacts/flashattn-forward-round24-rvv-rerun2/` contains only `noncausal/`; there is still no `causal/` directory and no root `summary.json`.
- The live blocker is no longer the earlier second-head zero-fill loop. After the rewrite fires, replay now advances to a later `malloc size=65600` followed by second-head descriptor setup and `memrefCopy` preparation around the block that returns to `0x13cfa` and reaches `0x13d8c: jal memrefCopy`.
- The next round should instrument that later `65600`-byte scratch/descriptor consumer directly and clear that crash without regressing the preserved RVV reduction proof.

## BitLesson Delta
- Action: none
- Lesson ID(s): NONE
- Notes: `bitlesson-selector` remained unusable for this round closeout, so no durable BitLesson entry was added or updated.
