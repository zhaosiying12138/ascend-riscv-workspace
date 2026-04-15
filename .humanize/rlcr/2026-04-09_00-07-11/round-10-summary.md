# Round 10 Summary

## Work Completed
- Fixed the official FlashAttention TTAdapter front-half legalization on the sanctioned `lower-hfusion -> convert-to-hivm` route instead of continuing to stop on the `m_ij = tl.maximum(tl.max(qk, 1) * softmax_scale, lse_i)` elementwise `linalg.generic`.
- Inserted `createConvertGenericToNamedOpPass()` before `createLinalgToHFusionConversionPass()` so straightforward Triton-kernel `linalg.generic` elementwise ops are rewritten before Linalg-to-HFusion marks generic ops illegal.
- Extended `ConvertGenericToNamedOp` to cover `arith.maxnumf` / `arith.minnumf` and the `f32 -> f16` truncation generic on the `p = p.to(v.dtype)` path by rewriting it into `hfusion.cast`.
- Promoted the official-shaped noncausal replay out of `/tmp` into [scripts/verify_flashattn_hivm_sidecar.py](/home/zhaosiying/codebase/compiler/ascend-riscv/scripts/verify_flashattn_hivm_sidecar.py), which replays `kernel.ttadapter.mlir` through `lower-hfusion`, `convert-to-hivm`, `lower-for-cpu-runner`, and `mlir-translate`.
- Hardened `ConvertHFusionToHIVM` so failed partial conversion returns immediately after `signalPassFailure()`; raw TTAdapter input still diagnoses the illegal `linalg.generic`, but it now exits cleanly with status `1` instead of segfaulting.

## Files Changed
- [HFusionPipelines.cpp](/home/zhaosiying/codebase/compiler/ascend-riscv/AscendNPU-IR/bishengir/lib/Dialect/HFusion/Pipelines/HFusionPipelines.cpp)
- [ConvertGenericToNamedOp.cpp](/home/zhaosiying/codebase/compiler/ascend-riscv/AscendNPU-IR/bishengir/lib/Dialect/HFusion/Transforms/ConvertGenericToNamedOp.cpp)
- [HFusionToHIVM.cpp](/home/zhaosiying/codebase/compiler/ascend-riscv/AscendNPU-IR/bishengir/lib/Conversion/HFusionToHIVM/HFusionToHIVM.cpp)
- [verify_flashattn_hivm_sidecar.py](/home/zhaosiying/codebase/compiler/ascend-riscv/scripts/verify_flashattn_hivm_sidecar.py)
- [goal-tracker.md](/home/zhaosiying/codebase/compiler/ascend-riscv/.humanize/rlcr/2026-04-09_00-07-11/goal-tracker.md)

## Validation
- `ninja -C build/ascendnpu-ir-pinned bishengir-opt`
  Rebuilt the pinned compiler with the Round 10 HFusion/HIVM changes.
- `build/ascendnpu-ir-pinned/bin/bishengir-opt artifacts/flashattn-forward-round7-recovery-rerun1/noncausal/bebf87320b104e540c4cf9780709b57050f0d7a99b41c7c6ad1d350c4495c457/kernel.ttadapter.mlir --lower-hfusion-pipeline='enable-triton-kernel-compile=true' -o /tmp/round10-lower-hfusion.mlir`
  Passed and produced a legal lower-HFusion sidecar from the official TTAdapter artifact.
- `build/ascendnpu-ir-pinned/bin/bishengir-opt /tmp/round10-lower-hfusion.mlir --convert-to-hivm-pipeline='enable-triton-kernel-compile=true' -o /tmp/round10-convert-to-hivm-from-hfusion-rerun.mlir`
  Passed and produced a legal explicit `HIVM` sidecar.
- `python scripts/verify_flashattn_hivm_sidecar.py --input-ttadapter artifacts/flashattn-forward-round7-recovery-rerun1/noncausal/bebf87320b104e540c4cf9780709b57050f0d7a99b41c7c6ad1d350c4495c457/kernel.ttadapter.mlir --output-dir artifacts/flashattn-hivm-sidecar-replay-round10`
  Passed. Emitted `kernel.lower_hfusion.mlir`, `kernel.hivm.mlir`, `kernel.lowered.mlir`, `kernel.ll`, and `summary.json`; the recorded LLVM IR size is `273854` bytes.
- `python -m py_compile scripts/verify_flashattn_hivm_sidecar.py`
  Passed.
- `build/ascendnpu-ir-pinned/bin/bishengir-opt artifacts/flashattn-forward-round7-recovery-rerun1/noncausal/bebf87320b104e540c4cf9780709b57050f0d7a99b41c7c6ad1d350c4495c457/kernel.ttadapter.mlir --convert-to-hivm-pipeline='enable-triton-kernel-compile=true' -o /tmp/round10-raw-ttadapter-direct-after-rebuild.mlir`
  Now fails cleanly with exit code `1` and the expected illegal `linalg.generic` diagnostic, without a segmentation fault.

## Remaining Items
- Rewire both live backend copies through the sanctioned explicit-`HIVM` route instead of the current TTAdapter fallback path.
- Rerun the accepted noncausal and causal public FlashAttention cases so the official artifact bundle itself contains `kernel.hivm.mlir` plus downstream LLVM/ELF outputs.
- After the explicit-`HIVM` public bundle exists again, resume queued work for symbol-scoped RVV hotspot proof and official partition/rejection evidence.

## BitLesson Delta
- Action: none
- Lesson ID(s): NONE
- Notes: `bitlesson-selector` did not produce a concrete lesson ID for the Round 10 front-half legalization or official-shaped replay tasks, so implementation proceeded with `NONE`.
