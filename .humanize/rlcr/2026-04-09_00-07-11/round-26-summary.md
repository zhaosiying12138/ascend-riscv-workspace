# Round 26 Summary

## Work Completed
- Reworked the no-`zfh` guest FP16 wrappers in `triton-ascend/third_party/ascend/backend/riscv_guest_fp16_wrappers.S` to use pure register moves (`fmv.x.w` / `fmv.w.x`) instead of the old stack `fsw` / `flw` round-trip, so the sanctioned helper boundary can be tested without the previous memory-based wrapper sequence.
- Bumped the compiler-side launcher ABI marker in `triton-ascend/third_party/ascend/backend/compiler.py` from `explicit-hivm-abi-v3` to `explicit-hivm-abi-v4` to force a fresh sanctioned helper-linked ELF for this round.
- Added focused runtime coverage in `triton-ascend/python/test/unit/runtime/test_driver.py` to pin the new wrapper source shape and kept the previously touched runtime tests green.
- Ran a fresh sanctioned width-4 public rerun under `artifacts/flashattn-forward-round26-rvv-rerun1/` and verified that the noncausal leaf `artifacts/flashattn-forward-round26-rvv-rerun1/noncausal/4c2eab734cbd05439f0e2768c7238b7161a839ba9c6214b5d66009f36f88b2dc` still preserves honest RVV reduction evidence.
- Reproduced the fresh v4 crash under host gdb and confirmed that the host-side stop is still `code_gen_buffer()` with `env->pc = 0x15f54`, so the live blocker is not specific to the old `fsw` / `flw` wrapper sequence.

## Files Changed
- `triton-ascend/third_party/ascend/backend/riscv_guest_fp16_wrappers.S`
- `triton-ascend/third_party/ascend/backend/compiler.py`
- `triton-ascend/python/test/unit/runtime/test_driver.py`
- `.humanize/rlcr/2026-04-09_00-07-11/goal-tracker.md`
- `.humanize/rlcr/2026-04-09_00-07-11/round-26-contract.md`
- `.humanize/rlcr/2026-04-09_00-07-11/round-26-summary.md`

## Validation
- `python -m py_compile triton-ascend/third_party/ascend/backend/compiler.py triton-ascend/python/test/unit/runtime/test_driver.py`
  - Passed.
- `pytest -q triton-ascend/python/test/unit/runtime/test_driver.py -k 'guest_malloc_return_site_rewrite or guest_memref_copy_repair or llvm_path_falls_back_to_standalone_install or hivm_handoff_forwards_riscv_target_options or riscv_guest_helper_sources_gate_on_zfh or riscv_guest_fp16_wrappers_use_register_moves or no_zfh_guest_runner_uses_external_fp16_helpers'`
  - Passed: `9 passed, 8 deselected in 1.13s`.
- `python scripts/run_flashattn_forward_acceptance.py --artifact-dir artifacts/flashattn-forward-round26-rvv-rerun1 --guest-trace --target-features '+m,+a,+f,+d,+c,+v,+zvl512b' --riscv-vectorize-width 4`
  - Fresh v4 rerun compiled and emitted `artifacts/flashattn-forward-round26-rvv-rerun1/noncausal/4c2eab734cbd05439f0e2768c7238b7161a839ba9c6214b5d66009f36f88b2dc`, but still stopped in `noncausal` with `SIGSEGV`; there is still no `causal/` directory or root `summary.json`.
- `python scripts/verify_flashattn_rvv_kernel.py --artifact-dir artifacts/flashattn-forward-round26-rvv-rerun1/noncausal/4c2eab734cbd05439f0e2768c7238b7161a839ba9c6214b5d66009f36f88b2dc`
  - Passed with explicit `vfredmax.vs` / `vfredosum.vs`.
- `readelf -sW /home/zhaosiying/.triton/cache/TC6rc0y9BUOfDidoxyOLcWGoObqcYhS11mAJ82-Istw/_fwd_kernel_prebuilt_riscv64_qemu_explicit-hivm-abi-v4_57c90d7049d3cff8.elf | rg '__extendhfsf2|__triton_riscv_extendhfsf2_bits|__truncsfhf2|__triton_riscv_truncsfhf2_bits'`
  - Confirmed fresh v4 helper-linked symbols in the new ELF.
- `gdb -q -batch ... --args qemu-riscv64 -L /usr/riscv64-linux-gnu /tmp/round26-gdb-replay/kernel.elf ...`
  - Reproduced the fresh v4 host-side crash in `code_gen_buffer()` and printed `env->pc = 0x15f54` from the `cpu_loop(env=...)` frame.

## Remaining Items
- The sanctioned width-4 public vector rerun still stops in `noncausal`; `artifacts/flashattn-forward-round26-rvv-rerun1/` has no `causal/` directory and no root `summary.json`.
- The fresh v4 wrapper rewrite did not move the host-side crash away from `env->pc = 0x15f54`, so the next round must instrument caller-state or descriptor corruption that survives the later second-head `malloc size=65600` path into that same helper-call edge.
- AC-5 hardening and the official AC-6 / AC-7 partition / rejection artifacts remain queued and untouched this round.

## BitLesson Delta
- Action: none
- Lesson ID(s): NONE
- Notes: `bitlesson-selector` again returned only the placeholder template (`LESSON_IDS: <comma-separated lesson IDs or NONE>`), so no reusable lesson entry was added this round.
