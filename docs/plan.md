# RISCV64+RVV FlashAttention Forward And Partitioned Execution Plan

## Goal Description

Build a first working path that takes the official Triton FlashAttention
forward kernel from `flash_attn/flash_attn_triton.py`, lowers it through
`triton-ascend` and `AscendNPU-IR`, explicitly passes through `HIVM`, and
produces a `RISCV64` backend with the `V` extension that can:

- run transparently through `qemu-riscv64` from Python
- show meaningful RVV code generation in FlashAttention hotspots
- preserve a vector-friendly lowering path through upstream dialects
- support future vectorized transcendental math lowering with scalar/libm
  fallback only where hardware support is currently absent
- provide a partitioned execution mechanism that can launch multiple
  `qemu-riscv64` instances, synchronize them, and move dependency data between
  them

The first delivery remains forward only and uses the official FlashAttention
Triton source unchanged as the kernel source of truth.

## Baseline Constraint

The canonical LLVM source baseline for this project is the commit recorded by
`triton-ascend` itself in
`/home/zhaosiying/codebase/compiler/ascend-riscv/triton-ascend/cmake/llvm-hash.txt`:

- `b5cc222d7429fe6f18c787f633d5262fac2e676f`

This hash is the required primary starting point for the shared LLVM / MLIR
toolchain used by both `triton-ascend` and `AscendNPU-IR` in this workspace.

`AscendNPU-IR`'s own pinned LLVM gitlink
`cd708029e0b2869e80abe31ddb175f7c35361f90` may be used only as a comparison or
compatibility reference when diagnosing patch drift, but it is not the
preferred implementation baseline for the final path.

Any divergence from the `triton-ascend` hash must be treated as an explicit,
documented exception with a concrete compatibility justification. The default
workflow must not continue by repeatedly repairing mismatches on an unrelated
LLVM branch when the `triton-ascend`-pinned baseline has not first been used as
the primary toolchain source of truth.

## Acceptance Criteria

Following TDD philosophy, each criterion includes positive and negative tests for deterministic verification.

- AC-1: The official FlashAttention forward lowering path reaches `HIVM`, then reaches RISCV64 LLVM IR and ELF through the `triton-ascend -> AscendNPU-IR` path.
  - Positive Tests (expected to PASS):
    - The official FlashAttention forward kernel emits `TTIR`.
    - The same path emits `HIVM` as an explicit artifact.
    - The emitted `HIVM` is lowered by `AscendNPU-IR` to LLVM dialect MLIR and LLVM IR carrying `riscv64-unknown-linux-gnu`, `target-cpu`, `target-features`, and `target-abi`.
    - The backend can generate `kernel.s`, `kernel.o`, and `kernel.elf` for a minimal accepted kernel path.
  - Negative Tests (expected to FAIL):
    - The path bypasses `HIVM`.
    - The path requires the Ascend NPU binary generation flow to continue.
    - The generated LLVM IR or ELF path lacks RISCV64 triple and RVV target metadata.

- AC-2: The RISCV64 path preserves a vector-friendly upstream lowering shape instead of scalarizing too early.
  - Positive Tests (expected to PASS):
    - `HIVM` / `HFusion` patterns lower into a pipeline built from upstream `LLVM`, `arith`, `math`, `scf`, `affine`, and `vector` dialects.
    - Intermediate IR inspection can show vector-friendly structure for accepted hotspot paths.
    - Unsupported transcendental math such as `exp2f` can be isolated behind scalar/libm fallback without forcing surrounding loops to become permanently scalar.
  - Negative Tests (expected to FAIL):
    - The RISCV path scalarizes `HIVM` / `HFusion` patterns immediately into plain scalar loops with no vector-friendly structure left.
    - Unsupported math ops force the entire hotspot path to remain scalar.
    - The implementation treats scalar libm fallback as the final design rather than a temporary substitution point for future vectorized math lowering.

- AC-3: The generated FlashAttention hotspot code uses RVV in a meaningful and reproducible way.
  - Positive Tests (expected to PASS):
    - FlashAttention hotspot symbols include `vsetvli`.
    - The hotspot includes vector loads and stores.
    - The hotspot includes vector arithmetic in `QK` / `PV` paths and vectorized reduction-style code in softmax-related paths.
    - RVV checks are symbol-scoped and fail if only scalar loops remain.
  - Negative Tests (expected to FAIL):
    - RVV instructions appear only in helper code or unrelated symbols.
    - Only scalar `flw` / `fadd.s` / `fsw` style loops appear in the FlashAttention hotspot.
    - RVV generation depends on accidental non-reproducible backend behavior.

- AC-4: Python execution of the official FlashAttention forward path automatically routes through `qemu-riscv64`.
  - Positive Tests (expected to PASS):
    - The public Python path keeps using the official FlashAttention Triton kernel.
    - The backend/runtime transparently compiles and runs through `qemu-riscv64`.
    - Cached artifacts can be reused for repeated accepted shapes.
  - Negative Tests (expected to FAIL):
    - The user must manually invoke QEMU.
    - The path depends on guest-side Python.
    - The path only emits artifacts and never actually executes them from Python.

- AC-5: The fixed forward acceptance matrix is numerically validated end to end.
  - Positive Tests (expected to PASS):
    - `bias=None`, `causal=False`, `fp16`, `B=1`, `H=2`, `S=128`, `D=64` matches a host reference within tolerance.
    - `bias=None`, `causal=True`, `fp16`, `B=1`, `H=2`, `S=128`, `D=64` matches a host reference within tolerance.
    - Validation records `max_abs_err` and `max_rel_err` under `artifacts/`.
  - Negative Tests (expected to FAIL):
    - Validation is performed only on toy kernels.
    - The official kernel file is modified instead of used as-is.
    - Numerical success is claimed without host reference comparison.

- AC-6: A partitioned multi-instance QEMU execution mechanism exists in the backend/runtime design and implementation path.
  - Positive Tests (expected to PASS):
    - The runtime can describe partition metadata for parallelizable axes.
    - Multiple `qemu-riscv64` instances can be launched concurrently for partitioned work.
    - There is a concrete synchronization and dependency-handoff mechanism between instances.
    - The implementation can reject unsupported partition graphs deterministically.
  - Negative Tests (expected to FAIL):
    - Partitioned execution is left as a vague future idea with no artifact, metadata, or launcher representation.
    - Parallel execution is faked by serially running slices without dependency handling.
    - Inter-instance dependencies are ignored or handled only manually outside the backend/runtime.

- AC-7: Scope remains disciplined for the first delivery.
  - Positive Tests (expected to PASS):
    - Backward remains out of scope.
    - The first accepted path remains forward only.
    - Unsupported modes are explicitly rejected rather than silently accepted.
  - Negative Tests (expected to FAIL):
    - The implementation claims full backward support.
    - The implementation silently broadens accepted configurations without lowering and validation.
    - The implementation declares completion with scalar-only hotspot code or without partition-aware runtime design.

## Path Boundaries

Path boundaries define the acceptable range of implementation quality and choices.

### Upper Bound (Maximum Acceptable Scope)

The implementation:

- clones and builds any required upstream repositories locally
- uses project-pinned LLVM baselines where possible and minimal workspace fallbacks where necessary
- preserves the official FlashAttention Triton source unchanged
- emits full intermediate and final artifacts
- supports transparent `qemu-riscv64` execution from Python
- lowers `HIVM` / `HFusion` into vector-friendly upstream dialect structure
- emits RVV-visible hotspot code
- includes a working partitioned multi-instance QEMU runtime mechanism
- validates both accepted FlashAttention forward configurations end to end

### Lower Bound (Minimum Acceptable Scope)

The implementation:

- uses the official FlashAttention forward kernel
- emits `TTIR`, `HIVM`, LLVM IR, assembly, object, and ELF
- routes accepted execution through QEMU from the backend
- proves that the lowering path can preserve vector-friendly IR shape
- proves that at least one real RISCV64 path reaches RVV code generation for the accepted hotspot direction
- includes a concrete partition metadata and launcher design with at least one executable multi-instance mechanism on a narrow accepted path

### Allowed Choices

- Can use:
  - the LLVM baseline pinned by `triton-ascend` as the primary shared baseline
  - `AscendNPU-IR`'s pinned LLVM tree only as a comparison or compatibility reference
  - standalone LLVM builds when specific tools are missing from the pinned build output
  - targeted FlashAttention-specific lowering patterns
  - scalar or libm fallback for unsupported vector transcendental ops
  - additional launcher metadata and guest-wrapper ABI evolution
  - multiple concurrent `qemu-riscv64` processes for partitioned execution
- Cannot use:
  - rewriting the official FlashAttention Triton kernel into a local replacement
  - skipping `HIVM`
  - relying on the Ascend NPU binary generation path for the first RISCV64 acceptance path
  - manual out-of-band orchestration as the only way to run or synchronize partitioned tasks
  - accepting scalar-only hotspot code as RVV success

## Feasibility Hints and Suggestions

> **Note**: This section is for reference and understanding only. These are conceptual suggestions, not prescriptive requirements.

### Conceptual Approach

One viable path is:

1. Keep the Triton front-end and `TTIR` emission intact.
2. Stabilize `TTIR -> HIVM`.
3. Reuse `AscendNPU-IR` as the explicit `HIVM` consumer.
4. For RISCV64+RVV, delay scalarization and preserve vector-friendly structure through `arith`, `math`, `scf`, `affine`, and `vector`.
5. For unsupported math such as `exp2f`, lower the local node to scalar/libm while keeping surrounding vectorizable structure intact.
6. Generate RISCV64 LLVM IR with explicit target triple, CPU, features, and ABI.
7. Produce assembly, object, and ELF, then execute through transparent QEMU launcher paths.
8. Add a partition metadata model and multi-instance launcher path for parallelizable axes.
9. Validate official FlashAttention forward numerics and RVV hotspot evidence.

### Relevant References

- `/home/zhaosiying/codebase/compiler/ascend-riscv/triton-ascend/third_party/ascend/backend/compiler.py` - Triton backend stage wiring
- `/home/zhaosiying/codebase/compiler/ascend-riscv/triton-ascend/third_party/ascend/backend/utils.py` - LLVM / MLIR / BiShengIR tool discovery
- `/home/zhaosiying/codebase/compiler/ascend-riscv/triton-ascend/third_party/ascend/backend/cpu_driver.py` - guest wrapper, ELF, and QEMU launcher logic
- `/home/zhaosiying/codebase/compiler/ascend-riscv/AscendNPU-IR/bishengir/lib/ExecutionEngine/ExecutionEnginePipelines.cpp` - CPU-runner lowering pipeline
- `/home/zhaosiying/codebase/compiler/ascend-riscv/AscendNPU-IR/tools/hivm_to_llvm.py` - source-level HIVM handoff tool
- `/home/zhaosiying/codebase/compiler/ascend-riscv/flash-attention/flash_attn/flash_attn_triton.py` - official FlashAttention Triton kernel source

## Dependencies and Sequence

### Milestones

1. Toolchain And Workspace Baseline
   - Phase A: use `triton-ascend/cmake/llvm-hash.txt` as the LLVM source of truth
   - Phase B: make the required MLIR / LLVM / BiShengIR / RISCV tools available in the workspace
   - Phase C: prove `HIVM -> LLVM IR` with RISCV target metadata

2. Triton RISCV Backend Tool Discovery And Artifact Flow
   - Phase A: ensure Triton finds the pinned workspace tools by default
   - Phase B: emit `TTIR`, `HIVM`, LLVM MLIR, LLVM IR, asm, object, ELF, and metadata artifacts
   - Phase C: keep the handoff kernel-only where appropriate

3. Structured Vector Lowering
   - Phase A: transform `HIVM` / `HFusion` into vector-friendly upstream IR shapes
   - Phase B: isolate scalar/libm fallback for unsupported transcendental math
   - Phase C: prove RVV-visible code generation on narrow accepted kernels

4. QEMU Runtime And Partition Metadata
   - Phase A: stabilize single-instance QEMU launcher behavior
   - Phase B: define partition metadata for split execution
   - Phase C: implement multi-instance QEMU execution and synchronization primitives

5. Official FlashAttention Integration
   - Phase A: drive official forward through the RISCV path
   - Phase B: enforce accepted-shape scope
   - Phase C: attach RVV hotspot checks and numerical validation

6. Partitioned FlashAttention Execution
   - Phase A: identify safe partition axes
   - Phase B: launch multiple QEMU instances for partitioned work
   - Phase C: validate dependency-aware correctness and artifact capture

## Implementation Notes

### Code Style Requirements

- Implementation code and comments must NOT contain plan-specific terminology such as "AC-", "Milestone", "Step", or "Phase"
- These terms are for plan documentation only, not for the resulting codebase
- Use descriptive, domain-appropriate naming in code instead

### Scope Discipline

- Keep the official FlashAttention Triton file as the source of truth
- Keep `HIVM` explicit in the lowering path
- Keep backward out of scope for the first accepted path
- Keep scalar/libm fallback local and replaceable
- Treat multi-instance QEMU orchestration as part of the backend/runtime design, not an external manual workflow

### Validation Discipline

- Do not accept IR-only success
- Do not accept ELF-only success
- Do not accept scalar-only hotspot code as RVV success
- Do not accept partitioned execution claims without concrete launcher, metadata, and synchronization behavior
