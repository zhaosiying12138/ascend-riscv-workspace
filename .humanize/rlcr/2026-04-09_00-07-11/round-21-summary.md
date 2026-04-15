# Round 21 Summary

## Work Completed
- Added a focused official-shaped execution-engine regression at `AscendNPU-IR/bishengir/test/ExecutionEngine/riscv-vreduce-rowwise.mlir`. It starts from the real `hivm.hir.vreduce <max>` / `<sum>` shape and fails if `convert-linalg-to-affine-loops` scalarizes the row-wise reductions or if full lowering regresses back to the old scalar LLVM fan-out shape.
- Landed a new RISCV-only row-wise reduction rewrite in `AscendNPU-IR/bishengir/lib/ExecutionEngine/ExecutionEnginePipelines.cpp`. Before `createConvertLinalgToAffineLoopsPass()` runs, supported `memref<128x128xf32> -> memref<128xf32>` max/sum reductions are rewritten into width-aware `vector.transfer_read` + vector combiner + `vector.reduction` loops using the configured `riscv_vectorize_width`.
- Verified that the official reduction-loss boundary from Round 20 is actually repaired now. Replaying the official `kernel.hivm.mlir` through the real `wrapper-name=` empty-string CPU-runner pipeline no longer produces scalar `affine.for` + scalar `arith.maxnumf` / `arith.addf` at the softmax max/sum hotspot.
- Re-ran the sanctioned public vector workflow on a fresh official artifact root. The new noncausal artifact under `artifacts/flashattn-forward-round21-rvv-rerun1/noncausal/d7beacdb910f3ccea1b897d9b052ce60c61a052179f860f15a96317746f8061a` now contains real reduction-style evidence in every layer that matters:
  - LLVM IR contains `@llvm.vector.reduce.fmax.v4f32` and `@llvm.vector.reduce.fadd.v4f32`.
  - `_fwd_kernel` assembly contains `vfredmax.vs` at `kernel.s:875` and `vfredosum.vs` at `kernel.s:1925`.
  - `scripts/verify_flashattn_rvv_kernel.py` reports `has_reduction=true`, `reduction_match_count=2`, and `pass=true`.
- Replayed the fresh failing artifact through the sanctioned replay entrypoint. The vector rerun still dies during `noncausal`, but the live blocker is now runtime completion of the vector path rather than softmax reduction scalarization.

## Files Changed
- `.humanize/rlcr/2026-04-09_00-07-11/goal-tracker.md`
- `.humanize/rlcr/2026-04-09_00-07-11/round-21-contract.md`
- `.humanize/rlcr/2026-04-09_00-07-11/round-21-summary.md`
- `AscendNPU-IR/bishengir/lib/ExecutionEngine/ExecutionEnginePipelines.cpp`
- `AscendNPU-IR/bishengir/test/ExecutionEngine/riscv-vreduce-rowwise.mlir`

## Validation
- `ninja -C build/ascendnpu-ir-pinned bishengir-opt`
  - Passed after fixing the new RISCV row-wise reduction rewrite build issues.
- `build/ascendnpu-ir-pinned/bin/bishengir-opt --mlir-disable-threading --lower-for-cpu-runner-pipeline='wrapper-name= target-triple=riscv64-unknown-linux-gnu data-layout=e-m:e-p:64:64-i64:64-i128:128-n32:64-S128 target-cpu=generic-rv64 target-features=+m,+a,+f,+d,+c,+v,+zvl512b target-abi=lp64d riscv-vectorize-width=4' --mlir-print-ir-after=convert-linalg-to-affine-loops AscendNPU-IR/bishengir/test/ExecutionEngine/riscv-vreduce-rowwise.mlir 2>&1 | build/ascendnpu-ir/bin/FileCheck AscendNPU-IR/bishengir/test/ExecutionEngine/riscv-vreduce-rowwise.mlir --check-prefix=CHECK-AFFINE`
  - Passed.
- `build/ascendnpu-ir-pinned/bin/bishengir-opt --lower-for-cpu-runner-pipeline='wrapper-name= target-triple=riscv64-unknown-linux-gnu data-layout=e-m:e-p:64:64-i64:64-i128:128-n32:64-S128 target-cpu=generic-rv64 target-features=+m,+a,+f,+d,+c,+v,+zvl512b target-abi=lp64d riscv-vectorize-width=4' AscendNPU-IR/bishengir/test/ExecutionEngine/riscv-vreduce-rowwise.mlir | build/ascendnpu-ir-pinned/bin/mlir-translate --allow-unregistered-dialect --mlir-to-llvmir | build/ascendnpu-ir/bin/FileCheck AscendNPU-IR/bishengir/test/ExecutionEngine/riscv-vreduce-rowwise.mlir --check-prefix=CHECK-LLVM`
  - Passed.
- `build/ascendnpu-ir-pinned/bin/bishengir-opt --lower-for-cpu-runner-pipeline='wrapper-name=wrapper target-triple=riscv64-unknown-linux-gnu data-layout=e-m:e-p:64:64-i64:64-i128:128-n32:64-S128 target-cpu=generic-rv64 target-features=+m,+a,+f,+d,+c,+v,+zvl512b target-abi=lp64d riscv-vectorize-width=4' AscendNPU-IR/bishengir/test/ExecutionEngine/lower-for-cpu-runner.mlir | build/ascendnpu-ir-pinned/bin/mlir-translate --allow-unregistered-dialect --mlir-to-llvmir | build/ascendnpu-ir/bin/FileCheck AscendNPU-IR/bishengir/test/ExecutionEngine/lower-for-cpu-runner.mlir --check-prefix=CHECK-RISCV-VEC-LLVMIR`
  - Passed, so the older width-4 guardrail still holds after the new official-shaped rewrite landed.
- `build/ascendnpu-ir-pinned/bin/bishengir-opt artifacts/flashattn-forward-round19-rvv-rerun1/noncausal/b29abc872fdf5b6fa9cf0b390e198ba88fe484a2396e1c24918191bd5d650cb5/kernel.hivm.mlir --mlir-disable-threading --lower-for-cpu-runner-pipeline='wrapper-name= target-triple=riscv64-unknown-linux-gnu data-layout=e-m:e-p:64:64-i64:64-i128:128-n32:64-S128 target-cpu=generic-rv64 target-features=+m,+a,+f,+d,+c,+v,+zvl512b target-abi=lp64d riscv-vectorize-width=4' --mlir-print-ir-after=convert-linalg-to-affine-loops >/tmp/round21-public-convert-affine.log 2>&1`
  - Passed. Inspection now shows `vector.reduction <maxnumf>` and `vector.reduction <add>` on the repaired official path instead of the old scalar `affine.for` reductions.
- `build/ascendnpu-ir-pinned/bin/bishengir-opt artifacts/flashattn-forward-round19-rvv-rerun1/noncausal/b29abc872fdf5b6fa9cf0b390e198ba88fe484a2396e1c24918191bd5d650cb5/kernel.hivm.mlir --lower-for-cpu-runner-pipeline='wrapper-name= target-triple=riscv64-unknown-linux-gnu data-layout=e-m:e-p:64:64-i64:64-i128:128-n32:64-S128 target-cpu=generic-rv64 target-features=+m,+a,+f,+d,+c,+v,+zvl512b target-abi=lp64d riscv-vectorize-width=4' | build/ascendnpu-ir-pinned/bin/mlir-translate --allow-unregistered-dialect --mlir-to-llvmir >/tmp/round21-public.ll`
  - Passed. `/tmp/round21-public.ll` now contains `@llvm.vector.reduce.fmax.v4f32` and `@llvm.vector.reduce.fadd.v4f32` on the repaired hotspot.
- `python scripts/run_flashattn_forward_acceptance.py --artifact-dir artifacts/flashattn-forward-round21-rvv-rerun1 --target-features '+m,+a,+f,+d,+c,+v,+zvl512b' --riscv-vectorize-width 4`
  - Still fails during `noncausal` with `qemu-riscv64` `SIGSEGV`, but it emits a fresh official artifact root for the repaired vector path.
- `python scripts/verify_flashattn_rvv_kernel.py --artifact-dir artifacts/flashattn-forward-round21-rvv-rerun1/noncausal/d7beacdb910f3ccea1b897d9b052ce60c61a052179f860f15a96317746f8061a`
  - Passed with `has_reduction=true`, `reduction_match_count=2`, and explicit matches for `vfredmax.vs` / `vfredosum.vs`.
- `python scripts/replay_qemu_artifact.py --artifact-dir artifacts/flashattn-forward-round21-rvv-rerun1/noncausal/d7beacdb910f3ccea1b897d9b052ce60c61a052179f860f15a96317746f8061a --timeout 10 --extra-qemu-arg=-d --extra-qemu-arg=in_asm`
  - Reproduced the fresh failure on the sanctioned replay path. The trace still reaches `_fwd_kernel` and later falls into `memrefCopy`, so the remaining blocker has moved fully onto runtime completion of the repaired vector path.

## Remaining Items
- AC-2 remains partial. The sanctioned vector public path now preserves real reduction-style RVV code in the noncausal hotspot, but the rerun still stops during `noncausal`, so there is still no fresh `causal/` directory and no root `summary.json` for the vector workflow.
- AC-3 is no longer blocked by scalarization on the repaired official noncausal artifact. The remaining work is to carry that repaired reduction path through a full sanctioned public vector rerun without regressing the new `llvm.vector.reduce.*` / `vfred*` evidence.
- AC-6 / AC-7 remain queued and unchanged; no official partition or rejection artifact landed this round.

## BitLesson Delta
- Action: none
- Lesson ID(s): NONE
- Notes: `bitlesson-selector` again returned only its placeholder template during this round, so there was no usable BitLesson selection to record.
