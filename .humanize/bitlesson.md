# BitLesson Knowledge Base

This file is project-specific. Keep entries precise and reusable for future rounds.

## Entry Template (Strict)

Use this exact field order for every entry:

```markdown
## Lesson: <unique-id>
Lesson ID: <BL-YYYYMMDD-short-name>
Scope: <component/subsystem/files>
Problem Description: <specific failure mode with trigger conditions>
Root Cause: <direct technical cause>
Solution: <exact fix that resolved the problem>
Constraints: <limits, assumptions, non-goals>
Validation Evidence: <tests/commands/logs/PR evidence>
Source Rounds: <round numbers where problem appeared and was solved>
```

## Entries

<!-- Add lessons below using the strict template. -->

## Lesson: Default RISCV F16 RVV Requires ZVFH And Width Inference
Lesson ID: BL-20260418-riscv-f16-rvv-auto-width
Scope: AscendNPU-IR/tools/hivm_to_llvm.py; triton-ascend/third_party/ascend/backend/compiler.py
Problem Description: RISC-V CPU kernels over `f16` can compile and even run correctly while still scalarizing the arithmetic path unless the backend is given both half-precision RVV features and a nontrivial fixed vector width. In practice, vecadd stayed at `vector<1xf16>` or lowered through soft-fp helpers unless the user manually supplied `+zfh,+zvfh` and `riscv-vectorize-width=8`.
Root Cause: The default target feature set omitted `+zfh,+zvfh`, and the CPU runner pipeline only consumed an explicit `riscv-vectorize-width` override. Without those features, LLVM could not legally lower `vector<8xf16>` arithmetic to RVV half instructions; without width inference, the pipeline fell back to width 1.
Solution: Enable `+zfh,+zvfh` in the default RISC-V target features and infer the fixed vector width from the HIVM tensor element type plus the minimum `zvl` width, clamped to a power-of-two lane count within one hardware VLEN.
Constraints: This heuristic is intentionally conservative and effectively targets `LMUL=1`. It is suitable for simple elementwise kernels but is not a full register-pressure cost model for larger fused kernels.
Validation Evidence: `artifacts/vecadd-auto3/summary.json` passed with `riscv_vectorize_width = 8`; the final disassembly in `artifacts/vecadd-auto3/.../kernel.disasm` contains `vle16.v`, `vfadd.vv`, and `vse16.v`.
Source Rounds: 1

## Lesson: Explicit HIVM Launcher ABI Must Follow Surviving Scalar Args
Lesson ID: BL-20260418-hivm-launcher-scalar-abi
Scope: triton-ascend/third_party/ascend/backend/compiler.py
Problem Description: When a constexpr or shape-derived scalar disappears during TTAdapter-to-HIVM lowering, the QEMU launcher can still package arguments according to the original Triton signature and crash immediately in guest execution with a null or misaligned argument decode.
Root Cause: The explicit HIVM launcher ABI recorder rejected kernels unless every original user scalar was still present in the final HIVM function signature. For cases like `num_blocks=1`, the lowered HIVM function constant-folded that scalar away, but the launcher metadata still expected it and shifted the launch/grid arguments into the wrong slots.
Solution: Derive the explicit launcher ABI from the actual HIVM argument list and only require that the trailing launch-grid tuple remains intact. Hidden memrefs, visible memrefs, and surviving user scalars must be packed according to the final lowered signature rather than the original pre-folding signature.
Constraints: This fix only addresses ABI packing after scalar elimination. It does not replace the need for separate validation of pointer ordering and hidden memref conventions.
Validation Evidence: Before the fix, `artifacts/vecadd-bigblock-auto/summary.json` failed with a guest SIGSEGV. After the fix, `artifacts/vecadd-bigblock-fix/summary.json` passed, and `artifacts/vecadd-bigblock-fix/.../metadata.json` records the corrected explicit HIVM ABI with one surviving user scalar.
Source Rounds: 1

## Lesson: Official RISCV QEMU FlashAttention Needs A Larger Guest Stack
Lesson ID: BL-20260419-riscv-qemu-stack-budget
Scope: triton-ascend/third_party/ascend/backend/compiler.py; triton-ascend/third_party/ascend/backend/cpu_driver.py
Problem Description: The official FlashAttention forward accepted cases can compile to a complete RISC-V ELF/disasm artifact stack and still die in public `qemu-riscv64` execution with `SIGSEGV` before any numerical validation runs.
Root Cause: The public QEMU user-mode path inherited the default 8 MiB guest stack, but the linked `_fwd_kernel` plus runtime/libm call chain consumed enough stack to hit QEMU's first-page guard (`SEGV_ACCERR` at `stack_base + 0xff0`). This was a launch-budget problem, not a compile or ELF-generation failure.
Solution: Default the `riscv64-qemu` launcher metadata to a 32 MiB guest stack and pass it through the public launcher as `QEMU_STACK_SIZE`, while still allowing explicit override through `TRITON_QEMU_STACK_SIZE`.
Constraints: This fix only covers the user-mode QEMU launch budget. It does not remove the existing FlashAttention-specific runtime repair logic that may still influence causal numerics.
Validation Evidence: `artifacts/flashattn-forward-round2-final/summary.json` passed with both accepted cases `completed = true` and `pass = true`; targeted runtime tests in `triton-ascend/python/test/unit/runtime/test_driver.py` passed after the launcher propagated the stack size.
Source Rounds: 2

## Lesson: Partitioned Head-Axis FlashAttention Must Rewrite Local Strides
Lesson ID: BL-20260419-riscv-partitioned-head-strides
Scope: triton-ascend/third_party/ascend/backend/cpu_driver.py
Problem Description: The supported official partitioned FlashAttention public path can emit `partition_plan.json` and complete both accepted cases, yet still return all-`NaN` outputs after splitting `Q/K/V/Out/Lse/TMP` across the head axis.
Root Cause: The partition planner handed head-axis tensor views to the QEMU launcher, but `_write_tensor_bytes()` stages every tensor through `.detach().cpu().contiguous()`. The kernel therefore consumed a dense local buffer while the scalar stride arguments (`stride_q*`, `stride_k*`, `stride_v*`, `stride_o*`) still described the original global layout.
Solution: When the planner slices a head-axis partition for `Q`, `K`, `V`, or `Out`, rewrite the matching stride scalar arguments to the staged contiguous local layout and keep `nheads` synchronized with the local slice.
Constraints: This lesson only covers the current forward accepted path where partitioned tensor staging is contiguous and the relevant FlashAttention stride scalars are explicit user arguments. Other partition schemes may need different local stride handling.
Validation Evidence: Before the fix, `artifacts/flashattn-forward-round3-partition-head/summary.json` recorded `NaN` errors for both accepted cases. After the fix, `artifacts/flashattn-forward-round3-partition-head-fix/summary.json` passed both accepted cases, and the new unit test `test_partition_plan_rewrites_head_axis_stride_scalars_for_contiguous_staging` passed.
Source Rounds: 3
