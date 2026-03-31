## Round 4 Summary

### What I changed

- Pivoted the live implementation work fully onto the project-pinned LLVM baseline for `AscendNPU-IR`:
  - prepared source comes from the repo-pinned `third-party/llvm-project` gitlink commit `cd708029e0b2869e80abe31ddb175f7c35361f90`
  - the build continues to use the reproducible `.deps/llvm-project-pinned` flow
- Fixed the pinned-baseline patch-stack regression that left `BiShengIRLinalgDialectExt` undefined:
  - regenerated `build-tools/patches/llvm-project/0051-[Huawei]-Modify-CMakeLists.patch` so it applies after the earlier Linalg extension patches on the pinned baseline
- Added a pinned-baseline LLVM fixup patch:
  - `build-tools/patches/llvm-project/0067-[Huawei]-fix-pinned-linalg-build-regressions.patch`
  - this adds the missing `mlir/Dialect/Tensor/Utils/Utils.h` include for `BubbleUpExtractSlice.cpp`
  - this also restores the missing `#endif` in `DropUnitDims.cpp`
- Committed the repository-controlled patch updates on `feat/riscv64-rvv-hivm-fa` as:
  - `28530e7` `Fix pinned LLVM patch flow and linalg build gaps`
- Continued the pinned-baseline bring-up after `bishengir-opt` linked:
  - removed the stale `mlir/Dialect/LLVMIR/LLVMOps.h` include from `bishengir/lib/ExecutionEngine/ExecutionEnginePipelines.cpp`
  - added `createConvertMathToLibmPass()` to the CPU-runner lowering pipeline so residual `math.erf` ops lower all the way to LLVM IR
  - committed that work on `feat/riscv64-rvv-hivm-fa` as:
    - `03a9575` `Lower cpu-runner math ops through libm`
- Continued the CPU-runner/triton integration after the LLVM codegen tools became available:
  - `build/ascendnpu-ir-pinned/bin/llc`
  - `build/ascendnpu-ir-pinned/bin/llvm-link`
  - `build/ascendnpu-ir-pinned/bin/llvm-objdump`
- Updated the CPU-runner pipeline and Triton handoff to support a kernel-only lowering path:
  - `bishengir/lib/ExecutionEngine/ExecutionEnginePipelines.cpp` now skips `CreateHostMainPass` when `wrapper-name` is empty
  - `triton-ascend/third_party/ascend/backend/compiler.py` now calls `hivm_to_llvm.py` with `--wrapper-name ""`
- Continued the RISCV vectorization work in the pinned CPU-runner pipeline:
  - changed the RISCV+RVV path from direct `convert-linalg-to-loops` to
    `convert-linalg-to-affine-loops + affine-super-vectorize`
  - fixed the post-vectorization lowering order so `createLowerAffinePass()`
    runs before `createConvertSCFToCFPass()`
- Updated `triton-ascend` workspace tool discovery:
  - `third_party/ascend/backend/utils.py` now prefers the pinned workspace `bishengir-opt`
  - `MLIR_ROOT` / `LLVM_ROOT` helpers now auto-discover pinned workspace tools before falling back to older installs
  - added regression coverage for the discovery order
  - committed that work on `feat/riscv64-rvv-qemu-fa` as:
    - `c3407a2d` `Prefer pinned bishengir workspace binaries`
    - `56957ecd` `Auto-discover pinned LLVM workspace tools`
- Started the partitioned multi-instance QEMU execution path in `triton-ascend`:
  - extended CPU backend options and packed metadata with partition configuration fields
  - added partition slicing, dependency wave scheduling, and linkage-based data handoff helpers in `cpu_driver.py`
  - added a standalone smoke script:
    - `/home/zhaosiying/codebase/compiler/ascend-riscv/scripts/run_partitioned_qemu_smoke.py`

### What I verified

- Re-ran `build-tools/apply_patches.sh` against a freshly reset `.deps/llvm-project-pinned` checkout.
- Verified the full patch apply now completes successfully on the pinned baseline, including the repaired `0051` and the new `0067` fixup patch.
- Re-ran the live `ninja -C build/ascendnpu-ir-pinned bishengir-opt -j8` build.
- Confirmed the previous pinned-baseline failures are resolved:
  - the old CMake-time error `BiShengIRLinalgDialectExt` missing no longer occurs
  - `mlir/lib/Dialect/Linalg/Transforms/BubbleUpExtractSlice.cpp` now compiles past the previous `tensor::isOffsetBytesAligned` error
  - `mlir/lib/Dialect/Linalg/Transforms/DropUnitDims.cpp` now compiles past the previous unterminated conditional directive error
- Verified the live build progressed well past the earlier Linalg blocker region and is now compiling deeper BiShengIR / MLIR targets (the build had reached the 800+/1844 range and was still advancing at the time of this summary).
- Verified the rebuilt pinned-baseline `bishengir-opt` exists and reports the current branch commit:
  - `/home/zhaosiying/codebase/compiler/ascend-riscv/build/ascendnpu-ir-pinned/bin/bishengir-opt --version`
  - result included `AscendNPU-IR.git 28530e7f4327`
- Verified a real `HIVM -> LLVM dialect MLIR -> LLVM IR` smoke run with the rebuilt binary:
  - input: a single-host-function split from `bishengir/test/ExecutionEngine/convert-hivm.mlir`
  - output artifacts:
    - `/home/zhaosiying/codebase/compiler/ascend-riscv/artifacts/smoke/convert-hivm-single.llvm.mlir`
    - `/home/zhaosiying/codebase/compiler/ascend-riscv/artifacts/smoke/convert-hivm-single.ll`
  - evidence:
    - LLVM MLIR carries `llvm.target_triple = "riscv64-unknown-linux-gnu"`
    - functions carry `target_cpu = "generic-rv64"`
    - functions carry `target_features = #llvm.target_features<["+m", "+a", "+f", "+d", "+c", "+v", "+zfh", "+zvl128b"]>`
    - LLVM IR carries `target triple = "riscv64-unknown-linux-gnu"`
    - LLVM IR attributes carry `"target-abi"="lp64d"` plus the RISCV CPU/features
- Verified a real `triton-ascend`-side `hivm_to_llvmmlir()` smoke path using a stub import harness instead of mocked subprocesses:
  - artifact directory:
    - `/home/zhaosiying/codebase/compiler/ascend-riscv/artifacts/smoke/triton-handoff/triton_handoff_smoke`
  - result:
    - `hivm_to_llvmmlir()` produced LLVM MLIR and emitted the expected artifacts through the backend path
- Verified the rebuilt pinned `llc/llvm-link/llvm-objdump` are the ones discovered by the Triton helper path:
  - `llc` resolves to `/home/zhaosiying/codebase/compiler/ascend-riscv/build/ascendnpu-ir-pinned/bin/llc`
  - `llvm-link` resolves to `/home/zhaosiying/codebase/compiler/ascend-riscv/build/ascendnpu-ir-pinned/bin/llvm-link`
  - `llvm-objdump` resolves to `/home/zhaosiying/codebase/compiler/ascend-riscv/build/ascendnpu-ir-pinned/bin/llvm-objdump`
- Verified the new kernel-only lowering behavior from the Triton handoff path:
  - resulting LLVM MLIR no longer contains `@main`, `getFileHandle`, `printDataF32`, or `dealloc_helper`
- Verified a real `triton-ascend -> HIVM -> LLVM -> RISCV asm -> ELF` codegen smoke for a minimal memref-only HIVM input:
  - input:
    - `/home/zhaosiying/codebase/compiler/ascend-riscv/artifacts/smoke/minimal_memref_vadd.mlir`
  - output artifacts:
    - `/home/zhaosiying/codebase/compiler/ascend-riscv/artifacts/smoke/triton-codegen-minimal/triton_codegen_minimal/kernel.llvm.mlir`
    - `/home/zhaosiying/codebase/compiler/ascend-riscv/artifacts/smoke/triton-codegen-minimal/triton_codegen_minimal/kernel.ll`
    - `/home/zhaosiying/codebase/compiler/ascend-riscv/artifacts/smoke/triton-codegen-minimal/triton_codegen_minimal/kernel.s`
    - `/home/zhaosiying/codebase/compiler/ascend-riscv/artifacts/smoke/triton-codegen-minimal/triton_codegen_minimal/kernel.elf`
    - `/home/zhaosiying/codebase/compiler/ascend-riscv/artifacts/smoke/triton-codegen-minimal/triton_codegen_minimal/kernel.disasm`
  - result:
    - asm bytes: `1993`
    - elf bytes: `3080`
    - symbol: `memref_vadd`
- Verified a second real `triton-ascend -> HIVM -> LLVM -> RISCV asm -> ELF` codegen smoke for the same minimal memref-only input after the affine-vectorize pipeline change:
  - output artifacts:
    - `/home/zhaosiying/codebase/compiler/ascend-riscv/artifacts/smoke/triton-codegen-affinevec/triton_codegen_affinevec/kernel.llvm.mlir`
    - `/home/zhaosiying/codebase/compiler/ascend-riscv/artifacts/smoke/triton-codegen-affinevec/triton_codegen_affinevec/kernel.ll`
    - `/home/zhaosiying/codebase/compiler/ascend-riscv/artifacts/smoke/triton-codegen-affinevec/triton_codegen_affinevec/kernel.s`
    - `/home/zhaosiying/codebase/compiler/ascend-riscv/artifacts/smoke/triton-codegen-affinevec/triton_codegen_affinevec/kernel.elf`
    - `/home/zhaosiying/codebase/compiler/ascend-riscv/artifacts/smoke/triton-codegen-affinevec/triton_codegen_affinevec/kernel.disasm`
  - result:
    - asm bytes: `11804`
    - elf bytes: `4072`
    - symbol: `memref_vadd`
- Verified the affine-vectorize path now emits visible RVV instructions for the minimal smoke:
  - `kernel.disasm` includes `vsetvli`
  - `kernel.disasm` includes masked `vle32.v` / `vse32.v`
  - `kernel.disasm` includes `vfadd.vv`
  - the corresponding LLVM dialect MLIR includes vectorized `llvm.intr.masked.load`, `llvm.intr.masked.store`, and `llvm.fadd` on vector types
- Verified the updated `triton-ascend` tool discovery behavior with a direct import harness:
  - `_get_bishengir_opt_path()` prefers `build/ascendnpu-ir-pinned/bin/bishengir-opt`
  - `_get_mlir_path("bin", "mlir-opt")` resolves to the pinned build-tree MLIR tool
  - `_get_llvm_path("bin", "clang")` falls back to the workspace standalone install only when the pinned tree does not provide that tool
- Verified the partitioned multi-instance QEMU mechanism with a standalone smoke:
  - command:
    - `python /home/zhaosiying/codebase/compiler/ascend-riscv/scripts/run_partitioned_qemu_smoke.py`
  - result:
    - `partitioned qemu smoke passed`
  - verified behaviors:
    - independent 2-way partitioning along axis 0
    - partition plan artifact emission
    - dependency-wave scheduling
    - producer-to-consumer tensor handoff via linkage metadata

### Current blockers / incomplete work

- The rebuilt pinned-baseline `bishengir-opt` now exists and is live, but the wider pinned LLVM toolchain is still incomplete for `triton-ascend` codegen.
- The pinned LLVM codegen tools are now live enough for a minimal asm/ELF smoke, but the generated code is still scalar and does not yet satisfy the RVV hotspot requirement.
- The pinned LLVM codegen tools and the RISCV-specific CPU-runner pipeline are now live enough to produce RVV code for a minimal accepted kernel, but this has not yet been transferred to the official FlashAttention path.
- The partitioned multi-instance mechanism now exists as executable launcher infrastructure, but it has not yet been applied to the official FlashAttention path.
- The current live blocker has moved from “toolchain cannot codegen RISCV ELF” to “structure/lower the Triton/Ascend path so FlashAttention hotspot kernels actually emit RVV instructions instead of scalar loops.”
- The next live blocker on the runtime side is moving from “no partition mechanism exists” to “connect the partition launcher and metadata to the accepted FlashAttention execution path with a real partition policy.”
- The artifact/ABI persistence work, official FlashAttention integration, RVV hotspot checks, and numerical acceptance runs remain unfinished.

### Why Round 4 is not complete yet

- AC-1: improved again; the pinned-baseline toolchain now reaches real `triton-ascend` asm/ELF generation for a minimal sample, but the stable ABI/launcher contract is still unfinished.
- AC-3: still blocked on the rebuilt toolchain, even though the Linalg-frontier LLVM patch issues have moved forward.
- AC-3: improved materially; a minimal accepted kernel now has RVV proof, but the official FlashAttention hotspots still do not.
- AC-6: partially addressed; the partition launcher mechanism and a dependency-aware smoke path exist, but the official FlashAttention path does not yet use them.
- AC-2 / AC-4 / AC-5: still not addressed in executable end-to-end form.

## Goal Tracker Update Request

### Requested Changes:
- Update the active LLVM patch-stack blocker note to reflect the current pinned-baseline state:
  - the old `BiShengIRLinalgDialectExt` CMake blocker is resolved in repository-controlled state
  - the old `BubbleUpExtractSlice.cpp` / `DropUnitDims.cpp` pinned-baseline compile blockers are resolved in repository-controlled state
  - the old `ExecutionEnginePipelines.cpp` include/layout blocker is resolved in repository-controlled state
  - the old `math.erf` residual-lowering blocker is resolved in repository-controlled state
  - the old “missing RISCV-capable `llc` / `llvm-link` / `llvm-objdump`” blocker is resolved in repository-controlled and built state
  - the current live blocker is now “get RVV vector instructions out of the real lowering path instead of scalar loops, then wire that into the official FlashAttention path”
- Add to Plan Evolution Log: Round 4 changed the pinned-baseline LLVM repair strategy from trying to decide the `0040` question globally up front to landing small, repository-controlled tail fixups that unblock the real pinned-baseline build frontier.
- Add to Plan Evolution Log: Round 4 also shifted the `triton-ascend` integration strategy from depending on environment-set `MLIR_ROOT` / `LLVM_ROOT` to explicit workspace auto-discovery, because the live workspace now carries multiple coexisting LLVM toolchains and the backend must prefer the pinned one by default.

### Justification:
- These updates align the tracker with the actual pinned-baseline build state after this round.
- The work in this round converted the pinned LLVM path from “fails before meaningful compilation” to “clean patch replay plus deep live compilation into the BiShengIR/MLIR target set”, which is a material change in the implementation frontier.

## Round 4 Addendum (2026-04-01)

### What I changed

- Corrected the LLVM baseline policy to follow `triton-ascend`'s own pinned
  hash instead of continuing on the `AscendNPU-IR` gitlink baseline:
  - source of truth:
    - `/home/zhaosiying/codebase/compiler/ascend-riscv/triton-ascend/cmake/llvm-hash.txt`
  - required commit:
    - `b5cc222d7429fe6f18c787f633d5262fac2e676f`
- Updated
  `/home/zhaosiying/codebase/compiler/ascend-riscv/AscendNPU-IR/build-tools/prepare_llvm20_source.sh`
  so that:
  - it first reads the sibling `triton-ascend/cmake/llvm-hash.txt`
  - `BISHENGIR_LLVM_COMMIT` still overrides when explicitly set
  - it can fetch the target commit via direct SHA or a `release/20.x` / `main`
    fallback
  - it cleans stale `.git/index.lock` and dirty worktree state before checkout
- Regenerated
  `/home/zhaosiying/codebase/compiler/ascend-riscv/AscendNPU-IR/build-tools/patches/llvm-project/0002-[Huawei][MLIR]-support-on-demand-bare-ptr-calling-convention-for.patch`
  against the correct `b5cc222d...` baseline:
  - adapted the on-demand bare-ptr calling-convention support to the newer
    `FunctionOpInterface` + `byValRefNonPtrAttrs` API
  - updated the patch to include the current `TypeConverter.cpp` implementation
    shape on this baseline
- Adapted
  `/home/zhaosiying/codebase/compiler/ascend-riscv/AscendNPU-IR/build-tools/patches/llvm-project/0015-[Huawei][MLIR]-enhance-loop-fuse-sibling.patch`
  so its `SCF/Utils.cpp` include hunk matches the `b5cc222d...` file header.
- Updated
  `/home/zhaosiying/codebase/compiler/ascend-riscv/docs/plan.md`
  to make the `triton-ascend` LLVM hash the explicit primary baseline
  constraint for the shared LLVM/MLIR toolchain.

### What I verified

- Ran the updated `prepare_llvm20_source.sh` from `AscendNPU-IR` and verified:
  - prepared path:
    - `/home/zhaosiying/codebase/compiler/ascend-riscv/AscendNPU-IR/.deps/llvm-project-pinned`
  - resulting commit:
    - `b5cc222d7429fe6f18c787f633d5262fac2e676f`
  - resulting head description:
    - `b5cc222d74 [MIR] Fix vreg flag vector memory leak (#112479)`
- Verified the regenerated `0002` patch on a clean `b5cc222d...` checkout:
  - `git apply --check ...0002...patch` returns success.
- Verified the adjusted `0015` patch on a clean `b5cc222d...` checkout after
  applying `0002`:
  - `git apply --check ...0015...patch` returns success.
- Re-ran `build-tools/apply_patches.sh` on the corrected `b5cc222d...`
  baseline with `BISHENGIR_SKIP_TORCH_MLIR_PATCHES=1`.
- Confirmed the patch frontier moved forward on the correct baseline:
  - `0002` now applies
  - `0015` now applies
  - the next real repository-controlled blocker is now:
    - `0022-[Huawei][MLIR]-fix--bufferization-allowing-unknown-call-returned-.patch`
    - first failing file:
      - `mlir/include/mlir/Dialect/Bufferization/IR/BufferizableOpInterface.h`

### Current blockers / incomplete work

- The workspace implementation had drifted onto the `AscendNPU-IR` gitlink pin;
  that policy mismatch is now corrected in both `plan.md` and the actual LLVM
  preparation script, but the downstream build/rebuild flow still needs to be
  re-driven on the `b5cc222d...` baseline.
- The corrected baseline no longer stops at `0002` or `0015`; the current patch
  stack frontier on the right baseline is `0022`.
- The existing `triton-ascend` build tree and editable-install attempt were
  still compiled against the previously selected LLVM toolchain state; they
  must be re-driven after the `b5cc222d...`-based patched toolchain is rebuilt.

### Why Round 4 is not complete yet

- AC-1: improved materially because the LLVM source-of-truth is now aligned
  with `triton-ascend` and the first two LLVM patch blockers on that baseline
  have been removed, but the corrected toolchain is not rebuilt yet.
- AC-2 / AC-4 / AC-5: still blocked on the rebuilt toolchain and local
  `triton-ascend` package path.
- AC-3 / AC-6: no regression, but the corrected baseline still needs to pass
  the remaining patch stack and rebuild before RVV hotspot and partitioned
  FlashAttention validation can continue.

## Goal Tracker Update Request

### Requested Changes:
- Add to Plan Evolution Log:
  - Round 4 pivoted the shared LLVM baseline from the `AscendNPU-IR`
    `third-party/llvm-project` gitlink commit to the `triton-ascend`
    `llvm-hash.txt` commit `b5cc222d7429fe6f18c787f633d5262fac2e676f`, because
    the user clarified that `triton-ascend`'s hash is the required primary
    source of truth.
- Update the active LLVM patch-stack note:
  - remove `0002` / `0015` as current blockers on the corrected baseline
  - record `0022` as the next repository-controlled blocker on the
    `b5cc222d...` baseline
- Update the environment/toolchain task note:
  - the shared LLVM preparation path now deterministically resolves to the
    `triton-ascend` hash through `prepare_llvm20_source.sh`
  - the outstanding work is now rebuilding the patched toolchain and re-driving
    `triton-ascend` against that corrected baseline

### Justification:
- These updates are required to align the tracker with the user-corrected
  baseline policy and the actual current implementation frontier.
- Without this tracker correction, the loop would keep reporting progress
  against the wrong LLVM source of truth and would misstate the first live
  blocker on the corrected baseline.
