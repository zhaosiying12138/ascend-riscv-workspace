# Ascend-Triton / AscendNPU-IR to RISCV64+RVV Draft

## Goal

The target is to make official Triton FlashAttention forward from
`Dao-AILab/flash-attention` lower through `triton-ascend` and `AscendNPU-IR`
to a `RISCV64` backend with the `V` extension, then run automatically through
`qemu-riscv64` from Python.

The first deliverable is intentionally narrow:

- Use the official `flash_attn/flash_attn_triton.py`.
- Support forward only.
- Keep the Python call pattern unchanged as much as possible.
- Lower explicitly through `HIVM`.
- Generate kernels that use RVV in the FlashAttention hot paths.
- Validate with:
  - `B=1`
  - `H=2`
  - `Sq=Sk=128`
  - `D=64`
  - `dtype=fp16`
  - `bias=None`
  - `causal=False` and `causal=True`

## Workspace Layout

This draft assumes a clean multi-repo workspace under the current directory.
Additional repositories are allowed to be cloned here during implementation if
needed.

Suggested layout:

- `triton-ascend/`
- `AscendNPU-IR/`
- `flash-attention/`
- `qemu/`
- `llvm-project/`
- `toolchains/`
- `build/`
- `install/`
- `artifacts/`
- `docs/`

Allowed dependencies to clone or install during implementation:

- `Ascend/triton-ascend`
- `Ascend/AscendNPU-IR`
- `Dao-AILab/flash-attention`
- `qemu-project/qemu`
- `llvm/llvm-project`
- `triton-lang/triton`
- `llvm/torch-mlir`
- `riscv-collab/riscv-gnu-toolchain`

Allowed local tool installation if missing:

- `cmake`
- `ninja`
- `clang`
- `lld`
- `llvm-link`
- `llc`
- `mlir-opt`
- `mlir-translate`
- `qemu-riscv64`
- `riscv64-linux-gnu-gcc` or equivalent cross toolchain
- required Python packages

## Branch And Commit Policy

Implementation should use separate local branches for the two main Ascend
repositories and keep local commits for each milestone.

Suggested branch names:

- `triton-ascend`: `feat/riscv64-rvv-qemu-fa`
- `AscendNPU-IR`: `feat/riscv64-rvv-hivm-fa`

Suggested commit groups:

1. Workspace and toolchain setup
2. Triton runtime and RISCV64+QEMU backend wiring
3. HIVM to RISCV64+RVV lowering and vectorization
4. Official FlashAttention end-to-end validation

## End-To-End Path

The intended pipeline is:

`official flash_attn_triton.py`
-> `Triton JIT / triton-ascend frontend`
-> `TTIR`
-> `HIVM`
-> `AscendNPU-IR CPU-runner / upstream lowering`
-> `LLVM IR`
-> `RISCV64 + RVV object / ELF`
-> `qemu-riscv64`
-> Python result and validation

Constraints:

- `HIVM` must be explicitly present in the pipeline.
- The first version does not use the Ascend NPU binary generation path.
- The first version does not implement backward.
- The first version does not require autotune.
- Python should trigger `qemu-riscv64` automatically through the backend.

## LLVM And MLIR Strategy

First, evaluate whether the `llvm-project` bundled inside `AscendNPU-IR` is
sufficient for:

- `MLIR ExecutionEngine`
- `LLVM RISCV target`
- `llc`
- `llvm-link`
- `mlir-opt`
- `mlir-translate`
- RVV code generation

If not, clone a standalone `llvm-project` in the workspace and migrate only the
minimum AscendNPU-IR patches required for:

- `HIVM -> upstream` conversion
- CPU-runner lowering
- RISCV64+RVV code generation

The priority is a reproducible toolchain, not strict dependence on a vendored
LLVM tree.

## Triton-Ascend Work

`triton-ascend` should provide:

1. Triton frontend and TTIR generation
2. Stable export of `HIVM`
3. A CPU backend path extended for `RISCV64 + QEMU`

Expected changes:

- Add a stable stop point after `HIVM`.
- Add RISCV target options to the CPU backend:
  - `target_triple`
  - `target_cpu`
  - `target_features`
  - `target_abi`
  - `qemu_executable`
  - `qemu_cpu`
  - `qemu_sysroot`
  - `emit_artifacts_dir`
  - `stop_after_hivm`
  - `rvv_opt_level`
- Remove or bypass the existing CPU path assumptions tied to `aarch64`.
- Emit full debug artifacts:
  - `ttir.mlir`
  - `hivm.mlir`
  - `llvm.mlir`
  - `llvm.ll`
  - `kernel.s`
  - `kernel.o`
  - `kernel.elf`
  - `metadata.json`
  - `disasm.txt`

## AscendNPU-IR Work

`AscendNPU-IR` should be used as the explicit `HIVM` consumer and the owner of
the generic lowering path to CPU and RISCV64.

Expected reuse:

- `execution-engine-convert-hivm-to-upstream`
- `lower-for-cpu-runner-pipeline`

Expected first-version exclusions:

- NPU-specific binary or object generation
- relocation logic for Ascend targets
- CANN runtime dependent paths
- NPU-only sync and device injection
- NPU-focused auto multi-buffer logic

Expected retained parts:

- `HIVM` generation
- `HIVM -> upstream` conversion
- CPU-runner backbone

Additional RISCV-specific work:

- attach RISCV triple, ABI, CPU, and feature string to the final LLVM IR
- add RVV-oriented canonicalization and lowering for FlashAttention hotspots

## Python And QEMU Execution

The runtime goal is:

- user calls official `flash_attn_triton.py`
- backend compiles for RISCV64+RVV
- backend automatically invokes `qemu-riscv64`
- results flow back to Python without a new user-facing API

This requires a transparent launcher that:

- packs input tensors
- invokes `qemu-riscv64`
- runs a guest-side kernel wrapper
- collects outputs
- returns outputs to Python
- compares outputs with a host reference

The first version uses user-mode `qemu-riscv64`, not guest Python.

## RVV Optimization Target

This effort is not limited to functional correctness. The generated kernel must
show meaningful RVV use in FlashAttention hot paths.

Priority hotspots:

1. `QK` and `PV` matrix multiplication loops
2. softmax row processing:
   - reduce max
   - exp
   - reduce sum
   - normalize

Strategy:

- do not rely only on generic LLVM auto-vectorization
- reshape hot paths into RVV-friendly structured IR early enough
- add RISCV/RVV-directed lowering or patterns where needed
- allow targeted patterns for FlashAttention forward without turning the first
  version into a general-purpose optimization framework

Preferred intermediate forms near the backend:

- `vector.transfer`
- `vector.contract`
- `vector.reduction` or equivalent reduction patterns
- strip-mined loops with explicit vectorized bodies

## Validation Criteria

### Functional Validation

The first version passes only if:

1. official `flash_attn_triton.py` forward is used
2. Python automatically goes through `qemu-riscv64`
3. end-to-end execution succeeds
4. outputs match the host reference within tolerance

### Numerical Validation

First acceptance configuration:

- `bias=None`
- `fp16`
- `B=1, H=2, S=128, D=64`
- `causal=False`
- `causal=True`

Suggested thresholds:

- `max_abs_err <= 1e-2`
- record `max_rel_err`

### RVV Instruction Validation

The kernel does not pass just because it runs. The generated hotspot assembly
must show RVV usage.

Minimum assembly checks:

- `vsetvli`
- vector load and store
- vector multiply-add or FMA style instructions
- vector reduction or an equivalent vectorized reduction sequence

If the hotspot remains scalar and RVV only appears incidentally, the result is
not accepted.

### Environment Preflight

Before full E2E validation, confirm:

- the cross compiler is usable
- `qemu-riscv64` supports RVV
- LLVM includes the RISCV target
- MLIR ExecutionEngine is enabled

## Suggested Milestones

### Milestone 1: Workspace And Toolchain

Goal:

- establish the workspace
- select the LLVM/MLIR source of truth
- validate `TTIR -> HIVM -> LLVM IR -> RISCV asm/object`
- use a tiny kernel such as vector add as a smoke test

Deliverables:

- workspace scripts
- toolchain build scripts
- minimal smoke test

### Milestone 2: Automatic QEMU Execution

Goal:

- integrate `qemu-riscv64` into the Triton runtime/backend
- make Python execution transparent

Deliverables:

- RISCV64+QEMU runtime path
- guest runner or wrapper

### Milestone 3: HIVM And RVV Hotspot Lowering

Goal:

- stabilize FlashAttention forward lowering shape
- ensure the matmul and softmax hotspots become RVV code

Deliverables:

- RISCV/RVV-oriented lowering or optimization passes
- disassembly checks

### Milestone 4: Official FlashAttention E2E

Goal:

- integrate the official FlashAttention Triton forward path
- validate both `causal=False` and `causal=True`
- capture debug artifacts and validation output

Deliverables:

- end-to-end Python validation script
- assembly and numerical validation records

## Risks

Main risks:

- `fp16` support quality across LLVM, QEMU, and RVV may be incomplete
- `tl.dot` and softmax reductions may not naturally lower into stable vector
  code
- Triton runtime assumes native execution today, so a transparent QEMU path
  needs careful ABI and buffer handling
- some AscendNPU-IR passes may carry implicit Ascend-target assumptions
- a standalone LLVM may drift from the AscendNPU-IR patch stack

Default handling:

- keep `HIVM` in the main pipeline
- bypass clearly NPU-only stages in the first version
- do forward first
- accept targeted FlashAttention-specific patterns in the first version

## Immediate Next Step

The next execution phase should produce a concrete implementation task list
covering:

- exact repository clones and branch creation
- LLVM source selection
- pass retention and pass disabling decisions
- Python runtime to QEMU integration points
- RVV hotspot checks
- local commit boundaries

This file is a draft only. It describes the intended implementation and
validation strategy but does not claim that any of the above has been executed
yet.
