# Round 11 Summary

## Work Completed
- Reproduced the live noncausal explicit-`HIVM` public-path crash on the current workspace-local Python backend and confirmed the fresh artifact bundle now records `qemu_launcher_version = explicit-hivm-abi-v2`.
- Verified the launcher/metadata path is no longer the live blocker: `grid=0` returns cleanly with `TRACE after-kernel`, while non-empty grids reach `TRACE before-kernel`, complete multiple `malloc` / `memrefCopy` helper calls, and then die inside the explicit kernel body on user-mode `qemu-riscv64`.
- Narrowed the stock executable crash to the explicit kernel body's scalar half-convert sequence. QEMU `in_asm` logs on the accepted noncausal artifact show the first hard failure around `_fwd_kernel` `0x136c6+`, where the stock `+zfh` path encounters repeated half-to-float conversion instructions that QEMU decodes as `illegal`.
- Proved a deeper alternative execution path exists: replaying the same `kernel.hivm.mlir` without `+zfh` still lowers to LLVM IR and assembly, but requires soft-fp `__extendhfsf2` / `__truncsfhf2`. A `/tmp` prototype that injects those helpers pushes execution beyond the original half-convert crash and into a later RVV-heavy region before user-mode QEMU segfaults again.
- Verified the new deeper crash is not explained by a blanket QEMU lack of RVV `e16,m8` support: minimal standalone `vsetvli/vle16.v/vse16.v` guest programs for both `m8` and `m4` run successfully under `qemu-riscv64`.
- Updated the mutable Goal Tracker to record that the remaining explicit-`HIVM` blocker is now split into two executable sub-problems: the stock `+zfh` half-convert path, and a later post-soft-fp RVV crash.

## Files Changed
- `.humanize/rlcr/2026-04-09_00-07-11/goal-tracker.md`
- `.humanize/rlcr/2026-04-09_00-07-11/round-11-summary.md`

## Validation
- Re-ran the official noncausal public-path repro with `TRITON_QEMU_GUEST_TRACE=1`; it now emits a fresh bundle under `artifacts/flashattn-forward-round11-current-repro/noncausal/4ba7874bfde141cb4a1e7188f87c7f20c7823af654c3667f585a07ce002994ce/` and reproduces the non-empty-grid QEMU crash on the live Python backend.
- Direct `qemu-riscv64` reruns on the fresh bundle confirmed `grid=0` exits `0` while `grid=1,1,1` still segfaults after helper progress.
- `qemu-riscv64 -d in_asm` on the stock explicit-`HIVM` ELF narrowed the first failure to the half-convert sequence around `_fwd_kernel` `0x136c6+`.
- `python AscendNPU-IR/tools/hivm_to_llvm.py ... --target-features +m,+a,+f,+d,+c,+v,+zvl128b` successfully regenerated non-empty LLVM IR and assembly from the same `kernel.hivm.mlir` without `+zfh`.
- A `/tmp` soft-fp prototype with `__extendhfsf2` / `__truncsfhf2` linked successfully and moved QEMU execution beyond the original stock crash point into a later RVV-heavy region.
- Minimal standalone guest programs using `vsetvli ... e16,m8` and `vsetvli ... e16,m4` both execute successfully under `qemu-riscv64`, so the later crash is not caused by universal lack of `e16,m8` support.

## Remaining Items
- Decide the sanctioned explicit-`HIVM` executable strategy for user-mode QEMU: retain `+zfh`, avoid `+zfh`, or provide explicit soft-fp half-convert support on the public path.
- Continue narrowing the later no-`zfh` / soft-fp RVV crash until the accepted noncausal explicit-`HIVM` kernel executes a non-empty grid successfully on user-mode QEMU.
- Only after explicit-`HIVM` execution is stable should the official accepted matrix be rerun to refresh `kernel.hivm.mlir`, `validation.json`, RVV hotspot proof, and partition/rejection evidence.

## BitLesson Delta
- Action: none
- Lesson ID(s): NONE
- Notes: No new BitLesson was added or modified in this round; the work narrowed the live runtime blocker but did not produce a reusable lesson entry yet.
