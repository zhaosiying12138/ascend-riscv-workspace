# Round 25 Summary

## Work Completed
- Repaired the touched runtime test surface in `triton-ascend/python/test/unit/runtime/test_driver.py` by moving the stray `--target-abi` / `llvm_mlir` assertions back out of `test_llvm_path_falls_back_to_standalone_install`.
- Added a fresh no-`zfh` helper/linkage path for the explicit guest launcher:
  - `cpu_driver.py` now gates helper sources with `_riscv_guest_has_zfh`.
  - generated `guest_runner.c` no longer embeds duplicate soft-fp `__extendhfsf2` / `__truncsfhf2` wrappers.
  - compiler/runtime both link standalone helper sources for the no-`zfh` guest path.
- Bumped the explicit guest launcher version from `explicit-hivm-abi-v2` to `explicit-hivm-abi-v3` in `compiler.py` so fresh `cpuelf` artifacts cannot silently reuse the old helper path.
- Reworked the standalone helper implementation twice:
  - first to prove the helper objects really enter fresh guest ELFs;
  - then from compiler-rt include-based helpers to pure integer bit-conversion helpers, so the no-`zfh` path no longer lowers through the compiler-rt `srcToRep` / `__extendXfYf2__` tree.
- Added focused runtime coverage that locks in the new helper gate and the “no inline guest soft-fp wrapper” contract.

## Files Changed
- `triton-ascend/third_party/ascend/backend/cpu_driver.py`
- `triton-ascend/third_party/ascend/backend/compiler.py`
- `triton-ascend/python/test/unit/runtime/test_driver.py`
- `triton-ascend/third_party/ascend/backend/riscv_guest_extendhfsf2_bits.c`
- `triton-ascend/third_party/ascend/backend/riscv_guest_truncsfhf2_bits.c`
- `triton-ascend/third_party/ascend/backend/riscv_guest_fp16_wrappers.S`
- `.humanize/rlcr/2026-04-09_00-07-11/goal-tracker.md`
- `.humanize/rlcr/2026-04-09_00-07-11/round-25-contract.md`
- `.humanize/rlcr/2026-04-09_00-07-11/round-25-summary.md`

## Validation
- `python -m py_compile triton-ascend/third_party/ascend/backend/compiler.py triton-ascend/third_party/ascend/backend/cpu_driver.py triton-ascend/python/test/unit/runtime/test_driver.py`
  - Passed.
- `pytest -q triton-ascend/python/test/unit/runtime/test_driver.py -k 'guest_malloc_return_site_rewrite or guest_memref_copy_repair or llvm_path_falls_back_to_standalone_install or hivm_handoff_forwards_riscv_target_options or riscv_guest_helper_sources_gate_on_zfh or no_zfh_guest_runner_uses_external_fp16_helpers'`
  - Passed: `8 passed, 8 deselected`.
- `python scripts/run_flashattn_forward_acceptance.py --artifact-dir artifacts/flashattn-forward-round25-rvv-rerun6 --guest-trace --target-features '+m,+a,+f,+d,+c,+v,+zvl512b' --riscv-vectorize-width 4`
  - Produced a fresh `explicit-hivm-abi-v3` ELF and proved the new external helper path is linked, but still died in `noncausal` with `SIGSEGV`.
- `python scripts/run_flashattn_forward_acceptance.py --artifact-dir artifacts/flashattn-forward-round25-rvv-rerun7 --guest-trace --target-features '+m,+a,+f,+d,+c,+v,+zvl512b' --riscv-vectorize-width 4`
  - Fresh v3 rerun still died in `noncausal`, but now uses a pure-integer helper ELF at `/home/zhaosiying/.triton/cache/cWcGnHgSbMXpXA1RAFfLR4oCUFYI-UKPVPkxhAyBtiA/_fwd_kernel_prebuilt_riscv64_qemu_explicit-hivm-abi-v3_bc810315d894a793.elf`.
- `python scripts/verify_flashattn_rvv_kernel.py --artifact-dir artifacts/flashattn-forward-round25-rvv-rerun7/noncausal/97327f877d8ba9a0146ab48de96a246cbadf3bc74581965755a33d3f96a0d373`
  - Passed with `has_reduction=true`, `reduction_match_count=2`, and explicit `vfredmax.vs` / `vfredosum.vs`.
- `readelf -sW` / `llvm-objdump -d` on the fresh Round 25 v3 ELF
  - Confirmed the old cached `__extendhfsf2_bits_entry` / compiler-rt helper tree is gone.
  - Confirmed fresh symbols `__triton_riscv_extendhfsf2_bits`, `__triton_riscv_truncsfhf2_bits`, `__extendhfsf2`, and `__truncsfhf2` are present in the new ELF.
- Host-side `gdb` replay against the fresh Round 25 v3 artifact
  - Round 25 rerun6 moved the QEMU host crash off the old `0x11ce0` / compiler-rt `0x16000` path and onto the new helper-linked image.
  - Round 25 rerun7 still crashes in QEMU TCG, but now at `env->pc = 0x15f54`, the fresh `__extendhfsf2` wrapper entry in the v3 ELF.

## Remaining Items
- The sanctioned width-4 public vector rerun still stops in `noncausal`; there is still no fresh `causal/` directory or root `summary.json` under `artifacts/flashattn-forward-round25-rvv-rerun7`.
- The live blocker is no longer stale cached helper code or compiler-rt `srcToRep`; it is now translation of the fresh v3 `__extendhfsf2` wrapper entry at `env->pc = 0x15f54` after the later second-head `malloc size=65600` path.
- The Round 24 raw-address return-site rewrite remains queued correctness debt; this round narrowed the live crash further, but did not prove the rewrite end-to-end.
- AC-5 hardening (`--guest-trace` clearing, tolerance-based pass/fail) and official AC-6 / AC-7 partition/rejection work remain out of scope until the sanctioned public vector rerun completes both accepted cases.

## BitLesson Delta
- Action: none
- Lesson ID(s): NONE
- Notes: Round 25 produced new runtime narrowing and helper-linkage behavior, but it did not yet close the sanctioned rerun or stabilize into a reusable solved pattern.
