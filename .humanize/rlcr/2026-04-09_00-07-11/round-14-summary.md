# Round 14 Summary

## Work Completed
- Added a sanctioned public-path RISC-V target-feature override: the live CPU backend now honors `TRITON_CPU_TARGET_FEATURES`, and the official acceptance entrypoint now exposes that surface as `--target-features`.
- Used the sanctioned override to complete a fresh explicit-`HIVM` accepted-matrix rerun on the real public path under scalar `rv64gc` features, producing fresh `noncausal/validation.json`, `causal/validation.json`, and root `summary.json` under `artifacts/flashattn-forward-round14-rerun4/`.
- Verified that the fresh passing public bundles still carry the explicit-`HIVM` route end to end (`kernel.ttir.mlir`, `kernel.ttadapter.mlir`, `kernel.hivm.mlir`, `kernel.llvm.mlir`, `kernel.ll`, `kernel.s`, `kernel.o`, `kernel.elf`) with `qemu_launcher_version = explicit-hivm-abi-v2`.
- Tightened the failed vector-path diagnosis before taking the sanctioned scalar override: reducing the CPU-runner vector width moved the live QEMU crash from the old `pc = 0x14296` region to fresh `pc = 0x1379a` and then `pc = 0x1366e`, proving the active vector-path blocker is the whole-register spill/reload plus `__extendhfsf2` helper path rather than the earlier launcher ABI issues.

## Files Changed
- `triton-ascend/python/triton/backends/ascend/compiler.py`
- `triton-ascend/third_party/ascend/backend/compiler.py`
- `scripts/run_flashattn_forward_acceptance.py`
- `.humanize/rlcr/2026-04-09_00-07-11/goal-tracker.md`
- `.humanize/rlcr/2026-04-09_00-07-11/round-14-summary.md`

## Validation
- `python -m py_compile scripts/run_flashattn_forward_acceptance.py triton-ascend/python/triton/backends/ascend/compiler.py triton-ascend/third_party/ascend/backend/compiler.py`
  - Passed.
- `python scripts/run_flashattn_forward_acceptance.py --artifact-dir artifacts/flashattn-forward-round14-rerun1 --guest-trace`
  - Failed on the real public path with `SIGSEGV`, but emitted a fresh explicit-`HIVM` noncausal bundle whose `kernel.llvm.mlir` had already shrunk to `vector<4xf32>` / `vector<4xf16>`.
- `gdb -q --batch ... --args qemu-riscv64 ... _fwd_kernel_prebuilt_riscv64_qemu_explicit-hivm-abi-v2_0a4047fcb19a24c4.elf ...`
  - Confirmed the width-4 public-path crash had moved to guest `pc = 0x1379a`.
- `python scripts/run_flashattn_forward_acceptance.py --artifact-dir artifacts/flashattn-forward-round14-rerun2 --guest-trace`
  - Failed on the real public path with `SIGSEGV`, but emitted a fresh explicit-`HIVM` noncausal bundle whose `kernel.llvm.mlir` had shrunk further to `vector<1xf32>` / `vector<1xf16>`.
- `gdb -q --batch ... --args qemu-riscv64 ... _fwd_kernel_prebuilt_riscv64_qemu_explicit-hivm-abi-v2_40a40284d7d4e0f8.elf ...`
  - Confirmed the width-1 public-path crash had moved again to guest `pc = 0x1366e`, in the `vs1r.v` / `__extendhfsf2` path.
- `python scripts/run_flashattn_forward_acceptance.py --artifact-dir artifacts/flashattn-forward-round14-rerun4 --guest-trace --target-features '+m,+a,+f,+d,+c'`
  - Passed and wrote `artifacts/flashattn-forward-round14-rerun4/{noncausal,causal}/validation.json` plus `artifacts/flashattn-forward-round14-rerun4/summary.json`.
- `python - <<'PY' ... read metadata.json from round14-rerun4 ... PY`
  - Confirmed both accepted passing bundles use `target_features = +m,+a,+f,+d,+c` and `qemu_launcher_version = explicit-hivm-abi-v2`.

## Remaining Items
- Recover official RVV arithmetic/reduction proof on a passing public explicit-`HIVM` bundle. The fresh validated Round 14 route is scalar (`+m,+a,+f,+d,+c`), and its `kernel.s` files contain no RVV instructions.
- Decide the sanctioned post-validation public-path strategy for AC-3: either restore a vector-capable target-feature set that still validates under user-mode QEMU, or produce an official RVV-capable artifact path tied back to the passing public workflow.
- After the RVV strategy is settled, run official partitioned public-path validation plus deterministic unsupported-mode rejection to close AC-6 / AC-7.

## BitLesson Delta
- Action: none
- Lesson ID(s): NONE
- Notes: `.humanize/bitlesson.md` still has no applicable lesson for the current QEMU/RVV translator failure class, so this round followed `NONE` and focused on restoring accepted-matrix execution through a sanctioned public-path target-feature override.
