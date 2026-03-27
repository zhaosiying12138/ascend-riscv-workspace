# RISCV64+RVV FlashAttention Forward Plan

## Goal Description

Build a first working path that takes the official Triton FlashAttention
forward kernel from `flash_attn/flash_attn_triton.py`, lowers it through
`triton-ascend` and `AscendNPU-IR`, explicitly passes through `HIVM`, generates
`RISCV64` code with the `V` extension, and runs it transparently through
`qemu-riscv64` from Python.

The first delivery is intentionally narrow:

- forward only
- official FlashAttention Triton source only
- explicit `HIVM` in the lowering path
- automatic `qemu-riscv64` execution from the backend/runtime
- RVV-visible code generation in FlashAttention hot paths
- validation on:
  - `B=1`
  - `H=2`
  - `Sq=Sk=128`
  - `D=64`
  - `dtype=fp16`
  - `bias=None`
  - `causal=False`
  - `causal=True`

## Acceptance Criteria

Following TDD philosophy, each criterion includes positive and negative tests for deterministic verification.

- AC-1: The lowering path from the official FlashAttention Triton forward kernel to `HIVM` and then to RISCV64 LLVM IR is implemented and reproducible.
  - Positive Tests (expected to PASS):
    - A driver command can import the official FlashAttention Triton forward kernel and emit `TTIR`.
    - The same kernel can emit `HIVM` as a stable intermediate artifact.
    - The resulting `HIVM` can be consumed by the `AscendNPU-IR` CPU-runner style lowering path and lowered to LLVM IR with a RISCV64 triple and RVV feature string.
    - Artifact emission produces at least `ttir.mlir`, `hivm.mlir`, `llvm.mlir`, `llvm.ll`, `kernel.s`, `kernel.o`, `kernel.elf`, and `metadata.json`.
  - Negative Tests (expected to FAIL):
    - The pipeline skips `HIVM` and lowers directly from Triton IR to LLVM IR.
    - The pipeline requires the Ascend NPU binary generation path or CANN-only runtime components to continue.
    - The generated LLVM IR has a non-RISCV triple or does not carry RVV-related target features.

- AC-2: Python execution of the official FlashAttention forward path automatically routes through `qemu-riscv64` without requiring a new user-facing API.
  - Positive Tests (expected to PASS):
    - The official Python entry path can trigger compilation and execution through the RISCV64+QEMU backend mode.
    - The runtime can invoke `qemu-riscv64`, pass input buffers to a guest-side wrapper, and recover outputs back into Python.
    - Re-running the same kernel shape can reuse cached artifacts instead of recompiling every time.
  - Negative Tests (expected to FAIL):
    - The user must manually launch `qemu-riscv64` outside the backend/runtime flow.
    - The path requires guest-side Python to run the kernel.
    - The path only emits an ELF binary but does not actually execute it from the Python-triggered flow.

- AC-3: The generated FlashAttention hotspot code uses RVV in a meaningful way, not just incidentally.
  - Positive Tests (expected to PASS):
    - The generated assembly or disassembly for the FlashAttention hotspot includes `vsetvli`.
    - The hotspot includes vector loads and stores for the main data path.
    - The hotspot includes vector arithmetic for the `QK`/`PV` matmul path and vectorized reduction-style code for the softmax path.
    - A dedicated RVV inspection check can detect these required instruction patterns in the expected hotspot symbols.
  - Negative Tests (expected to FAIL):
    - Only scalar loops appear in the hotspot while RVV instructions occur elsewhere incidentally.
    - RVV instructions appear only in setup code and not in the core matmul or softmax loops.
    - The lowering relies entirely on accidental backend auto-vectorization and cannot reproduce RVV hotspot generation across rebuilds.

- AC-4: The first end-to-end numerical validation for the official FlashAttention forward path passes on the fixed acceptance shapes.
  - Positive Tests (expected to PASS):
    - `bias=None`, `causal=False`, `fp16`, `B=1`, `H=2`, `S=128`, `D=64` matches a host reference within the agreed tolerance.
    - `bias=None`, `causal=True`, `fp16`, `B=1`, `H=2`, `S=128`, `D=64` matches a host reference within the agreed tolerance.
    - Validation records `max_abs_err` and `max_rel_err` for each accepted case.
  - Negative Tests (expected to FAIL):
    - The path only validates on a simplified toy kernel and not on the official FlashAttention forward implementation.
    - The path changes the FlashAttention kernel source instead of using the official file as the kernel source of truth.
    - The result is accepted without a numerical comparison against a host reference.

- AC-5: The implementation remains narrowly scoped to the first delivery and does not silently expand to unsupported features.
  - Positive Tests (expected to PASS):
    - Backward is explicitly out of scope in the first implementation.
    - Autotune is not required for the first accepted path.
    - The first accepted path is limited to the fixed forward validation matrix and can clearly reject unsupported extensions.
  - Negative Tests (expected to FAIL):
    - The implementation claims support for backward without dedicated lowering, runtime wiring, and validation.
    - The implementation broadens scope to arbitrary FlashAttention configurations without preserving the fixed acceptance path.
    - The implementation depends on unrelated performance features before the first end-to-end path works.

## Path Boundaries

Path boundaries define the acceptable range of implementation quality and choices.

### Upper Bound (Maximum Acceptable Scope)

The implementation:

- clones any required upstream repositories into the workspace
- builds or installs the missing local toolchain pieces needed for RISCV64+RVV
- preserves the official FlashAttention Triton source as the kernel source of truth
- adds a transparent RISCV64+QEMU execution mode in `triton-ascend`
- reuses `AscendNPU-IR` as the explicit owner of the `HIVM -> upstream -> LLVM` lowering path
- emits full intermediate and final artifacts
- adds deterministic RVV hotspot checks
- validates both fixed forward acceptance configurations end to end

This is the most complete acceptable first version. It still stays within the forward-only scope and does not require backward, guest Python, or broad performance benchmarking.

### Lower Bound (Minimum Acceptable Scope)

The implementation:

- uses the official FlashAttention forward Triton kernel
- produces `TTIR`, `HIVM`, LLVM IR, and a runnable RISCV64 ELF
- runs that ELF automatically through `qemu-riscv64` from the Python-triggered backend flow
- validates at least the fixed non-causal forward acceptance case numerically
- proves RVV use in the core hotspot with deterministic disassembly checks

This is the least acceptable implementation. A version that only lowers to IR, only emits ELF, or only runs a toy kernel is below the lower bound.

### Allowed Choices

- Can use:
  - additional local clones such as `llvm-project`, `qemu`, `triton`, `torch-mlir`, or `riscv-gnu-toolchain`
  - local installation of missing toolchain dependencies
  - targeted FlashAttention-specific lowering patterns for the forward hotspot
  - `AscendNPU-IR` CPU-runner and `HIVM -> upstream` infrastructure as the generic lowering backbone
  - artifact caching and debug dumps
- Cannot use:
  - replacing the official FlashAttention Triton kernel with a rewritten local kernel
  - skipping `HIVM`
  - relying on the Ascend NPU binary generation path for the first accepted RISCV64 path
  - requiring manual out-of-band QEMU invocation by the user
  - declaring success based on scalar code generation without RVV hotspot evidence

## Feasibility Hints and Suggestions

> **Note**: This section is for reference and understanding only. These are conceptual suggestions, not prescriptive requirements.

### Conceptual Approach

One viable implementation path is:

1. Add a RISCV64-oriented CPU backend mode in `triton-ascend`.
2. Keep `make_ttir` and the Triton front-end pieces intact.
3. Add a stable stop point that emits `HIVM`.
4. Hand the `HIVM` output to `AscendNPU-IR` and reuse the existing `HIVM -> upstream` and CPU-runner lowering path.
5. Attach RISCV64 triple, ABI, CPU, and RVV features late enough that the generic lowering still works but early enough that LLVM code generation is deterministic.
6. Add targeted RVV-friendly reshaping or lowering for the FlashAttention forward hotspot so that:
   - `QK` and `PV` map toward vectorized matmul-style loops
   - softmax reductions map toward vectorized reduction-style loops
7. Extend the runtime launcher so a Python call to the official kernel transparently compiles and invokes a `qemu-riscv64` guest wrapper.
8. Validate numerics and inspect generated assembly for hotspot RVV patterns.

### Relevant References

Expected code locations after the upstream repositories are cloned:

- `triton-ascend/third_party/ascend/backend/compiler.py` - existing CPU and NPU stage wiring
- `triton-ascend/python/triton/compiler/compiler.py` - compiled kernel construction and launcher integration
- `AscendNPU-IR/bishengir/lib/ExecutionEngine/ExecutionEnginePipelines.cpp` - CPU-runner lowering pipeline
- `AscendNPU-IR/bishengir/lib/ExecutionEngine/ConvertHIVMToUpstream.cpp` - `HIVM -> upstream` conversion
- `flash-attention/flash_attn/flash_attn_triton.py` - official FlashAttention Triton forward kernel source

## Dependencies and Sequence

### Milestones

1. Workspace and Toolchain Foundation
   - Phase A: clone required upstream repositories into the local workspace
   - Phase B: determine whether the vendored `llvm-project` inside `AscendNPU-IR` is sufficient or whether a standalone `llvm-project` clone is required
   - Phase C: ensure the local environment has a usable RISCV64 toolchain, `qemu-riscv64`, LLVM tools, and MLIR ExecutionEngine support

2. Triton-Ascend RISCV64+QEMU Backend Wiring
   - Phase A: add a RISCV64 CPU backend mode and target options
   - Phase B: emit `TTIR`, `HIVM`, LLVM, object, ELF, and metadata artifacts
   - Phase C: extend the launcher/runtime path so Python-triggered execution can transparently invoke `qemu-riscv64`

3. AscendNPU-IR HIVM To RISCV64 Lowering
   - Phase A: reuse `HIVM -> upstream` and CPU-runner lowering as the generic path
   - Phase B: bypass or disable Ascend NPU-only binary generation and runtime-dependent passes
   - Phase C: attach RISCV64 target information and add RVV-oriented lowering or canonicalization where needed

4. FlashAttention Forward Integration
   - Phase A: drive the official `flash_attn_triton.py` forward kernel through the new lowering path
   - Phase B: implement fixed-shape host reference generation and result comparison
   - Phase C: add RVV disassembly checks for the expected hotspot symbols

5. First End-To-End Validation
   - Phase A: validate the fixed non-causal forward configuration
   - Phase B: validate the fixed causal forward configuration
   - Phase C: record artifacts, errors, and RVV evidence for both accepted cases

Milestone 2 depends on Milestone 1. Milestone 3 depends on the artifact and runtime structure introduced in Milestone 2. Milestone 4 depends on Milestones 2 and 3. Milestone 5 depends on all previous milestones.

## Implementation Notes

### Code Style Requirements

- Implementation code and comments must NOT contain plan-specific terminology such as "AC-", "Milestone", "Step", "Phase", or similar workflow markers
- These terms are for plan documentation only, not for the resulting codebase
- Use descriptive, domain-appropriate naming in code instead

### Scope Discipline

- Keep the first implementation forward only
- keep the official FlashAttention Triton file as the source of truth
- keep `HIVM` explicit in the path
- keep the user-facing Python invocation simple
- add RVV checks early so scalar regressions are caught immediately

### Validation Discipline

- Do not accept an implementation that only emits IR or only emits ELF
- Do not accept an implementation that only works for a toy kernel
- Do not accept an implementation that claims RVV support without hotspot disassembly evidence
