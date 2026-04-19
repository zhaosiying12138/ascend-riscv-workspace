# Ascend Triton RISC-V/QEMU Smoke Tests

This workspace wires the Ascend Triton CPU backend to a `riscv64-qemu` execution path. The tutorial scripts can now be used as natural end-to-end smoke tests: they compile Triton kernels to RISC-V ELF, launch them through `qemu-riscv64`, print reference/output tensors, and write validation artifacts.

## Prerequisites

For the existing development workspace, activate the Python environment that already has PyTorch, Triton, and the Ascend backend installed:

```bash
cd /home/zhaosiying/codebase/compiler/ascend-riscv
conda activate py312
```

System/runtime requirements:

- `qemu-riscv64` must be available in `PATH`, or pass `--qemu-executable`.
- A RISC-V sysroot should be available, normally `/usr/riscv64-linux-gnu`, or pass `--qemu-sysroot`.
- FlashAttention forward uses the official FlashAttention Triton entry point and currently still requires CUDA tensors for the Python/frontend side. The generated kernel itself is executed by QEMU.
- The workspace expects the local `triton-ascend`, `AscendNPU-IR`, LLVM/BiShengIR tools, and build/install directories prepared as in this checkout.

To clone the managed repositories in a fresh workspace:

```bash
./scripts/bootstrap-workspace.sh
```

This script clones `triton-ascend`, `AscendNPU-IR`, `flash-attention`, and optionally `qemu`, then switches the local feature branches used by this work.

## Tutorial Smoke Tests

Run these from the repo root:

```bash
python triton-ascend/python/tutorials/01-vector-add.py
python triton-ascend/python/tutorials/02-fused-softmax.py
python triton-ascend/python/tutorials/03-matrix-multiplication.py
python triton-ascend/python/tutorials/06-fused-attention.py
```

Each command defaults to the RISC-V/QEMU smoke path and prints:

- the PyTorch/reference tensor
- the Triton/QEMU tensor
- `The maximum difference between torch and triton is ...`

Artifacts are written under:

```text
artifacts/tutorials/vector-add/
artifacts/tutorials/softmax/
artifacts/tutorials/gemm/
artifacts/tutorials/flash-attention/
```

To run the original CUDA tutorial body instead of the RISC-V smoke path:

```bash
python triton-ascend/python/tutorials/01-vector-add.py --cuda-tutorial
```

or:

```bash
TRITON_TUTORIAL_BACKEND=cuda python triton-ascend/python/tutorials/01-vector-add.py
```

## Direct Acceptance Scripts

The tutorial scripts delegate to these acceptance harnesses.

### vecadd

```bash
python scripts/run_vecadd_acceptance.py \
  --artifact-dir artifacts/vecadd-run \
  --size 256 \
  --block-size 64 \
  --num-blocks 1 \
  --num-stages 1 \
  --print-results
```

Large block auto-subtile smoke:

```bash
python scripts/run_vecadd_acceptance.py \
  --artifact-dir artifacts/vecadd-bigblock-run \
  --size 4096 \
  --block-size 2048 \
  --num-blocks 1 \
  --num-stages 3 \
  --print-results
```

### softmax

```bash
python scripts/run_softmax_acceptance.py \
  --artifact-dir artifacts/softmax-run \
  --rows 4 \
  --cols 8 \
  --block-size 8 \
  --print-results
```

### GEMM

```bash
python scripts/run_gemm_acceptance.py \
  --artifact-dir artifacts/gemm-run \
  --m 8 \
  --n 8 \
  --k 8 \
  --block-size-m 1 \
  --block-size-n 1 \
  --block-size-k 8 \
  --print-results
```

Note: this is a correctness-first scalar-cell GEMM smoke. It proves compile/execute/accuracy through the public RISC-V/QEMU path, but it is not yet the high-performance tiled `tl.dot` tutorial kernel.

### FlashAttention forward

```bash
python scripts/run_flashattn_forward_acceptance.py \
  --flash-attn-root flash-attention \
  --artifact-dir artifacts/flashattn-forward-run \
  --print-results
```

Partitioned head-axis smoke:

```bash
python scripts/run_flashattn_forward_acceptance.py \
  --flash-attn-root flash-attention \
  --artifact-dir artifacts/flashattn-forward-partition-run \
  --partition-workers 2 \
  --partition-axis 0 \
  --partition-arg-names '["Q","K","V","Out","Lse","TMP"]'
```

## Dump LLVM IR and RISC-V ASM

Two environment variables control stdout dumping:

```bash
TRITON_RISCV_DUMP_LLVM_IR=1 python triton-ascend/python/tutorials/01-vector-add.py
TRITON_RISCV_DUMP_ASM=1 python triton-ascend/python/tutorials/01-vector-add.py
```

Enable both:

```bash
TRITON_RISCV_DUMP_LLVM_IR=1 \
TRITON_RISCV_DUMP_ASM=1 \
python triton-ascend/python/tutorials/01-vector-add.py
```

The same files are also emitted into the artifact leaf directory:

```text
kernel.ll
kernel.s
kernel.elf
kernel.disasm
metadata.json
```

## QEMU Execution Evidence

Every QEMU launch writes a run log into the artifact leaf:

```text
partition0_qemu_run.json
```

It records:

- `executed_by_qemu: true`
- `status: "passed"` or `"failed"`
- `returncode`
- the actual `qemu-riscv64 ... kernel.elf ...` command
- the launch grid
- QEMU stack size
- captured stdout/stderr

Example inspection:

```bash
find artifacts/tutorials/vector-add -name 'partition*_qemu_run.json' -print -exec cat {} \;
```

To preserve full staged success artifacts as well:

```bash
TRITON_QEMU_SAVE_SUCCESS_ARTIFACTS=1 python triton-ascend/python/tutorials/01-vector-add.py
```

To enable guest-side trace logging:

```bash
python triton-ascend/python/tutorials/01-vector-add.py --guest-trace
```

## Useful Overrides

All direct harnesses support QEMU overrides:

```bash
--qemu-executable /path/to/qemu-riscv64
--qemu-sysroot /usr/riscv64-linux-gnu
--qemu-cpu max
```

Equivalent environment variables:

```bash
TRITON_QEMU_EXECUTABLE=/path/to/qemu-riscv64
TRITON_QEMU_SYSROOT=/usr/riscv64-linux-gnu
TRITON_QEMU_CPU=max
```

RISC-V target features default to:

```text
+m,+a,+f,+d,+c,+v,+zvl128b,+zfh,+zvfh
```

You can override them for experiments:

```bash
TRITON_CPU_TARGET_FEATURES='+m,+a,+f,+d,+c,+v,+zvl128b,+zfh,+zvfh' \
python triton-ascend/python/tutorials/01-vector-add.py
```

## Current Smoke Status

Current tutorial smoke artifacts show:

- `vecadd`: compile, QEMU execute, and accuracy pass; RVV `vle16.v / vfadd.vv / vse16.v` is present.
- `softmax`: compile, QEMU execute, and accuracy pass on a non-trivial row-wise smoke.
- `GEMM`: compile, QEMU execute, and accuracy pass for scalar-cell correctness smoke.
- `FlashAttention`: official forward noncausal and causal cases compile, execute under QEMU, and pass tolerance.
