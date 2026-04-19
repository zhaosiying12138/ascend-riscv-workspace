# Ascend RISC-V Workspace

这个仓库是 Ascend Triton RISC-V/QEMU 后端的可复现 workspace。用户只需要拉这一个仓库，就能拿到我这轮修改过的 `triton-ascend`、`AscendNPU-IR`、测试 harness、README、脚本和固定版本的外部依赖。

## 快速开始

推荐在已有 Python 环境里执行，当前开发环境使用的是 `py312`：

```bash
git clone git@github.com:zhaosiying12138/ascend-riscv-workspace.git
cd ascend-riscv-workspace

conda activate py312
./scripts/setup-workspace.sh
./scripts/build-workspace.sh
./scripts/test-workspace.sh
```

如果机器上已经有可用的 `qemu-riscv64`、RISC-V sysroot 和 AscendNPU-IR/LLVM 工具链，可以只做 Python editable install：

```bash
SKIP_PIP_INSTALL=0 INIT_HEAVY_SUBMODULES=0 ./scripts/setup-workspace.sh
```

## 仓库结构

相关源码以 submodule 固定在 `thirdparty/`：

```text
thirdparty/triton-ascend      Triton Ascend backend，包含 RISC-V/QEMU 编译和 runtime 修改
thirdparty/AscendNPU-IR       workspace 直接使用的 AscendNPU-IR，包含 HIVM -> LLVM/RISC-V lowering 修改
thirdparty/flash-attention    官方 FlashAttention frontend/reference
thirdparty/qemu               QEMU，可选本地编译 riscv64-linux-user
thirdparty/llvm-project       LLVM 源码，可选工具链构建
```

`setup-workspace.sh` 会创建兼容 symlink：

```text
triton-ascend   -> thirdparty/triton-ascend
AscendNPU-IR    -> thirdparty/AscendNPU-IR
flash-attention -> thirdparty/flash-attention
qemu            -> thirdparty/qemu
llvm-project    -> thirdparty/llvm-project
```

这些 symlink 保证旧命令仍然可用，例如：

```bash
python triton-ascend/python/tutorials/01-vector-add.py
```

## 分支和版本

有本地修改的两个核心仓库被推到了同一个 remote 的 submodule 分支：

```text
submodules/triton-ascend                  9d6b41e724e2fe4d2ed8f2180fa8a5b98bb40934
submodules/ascendnpu-ir                  9ab6b4284c7a291fb9a4cca81fdcbaa676675575
submodules/ascendnpu-ir-triton-vendor    8c3a8a7cce7c5ab650212873f433f7239192eb82
```

`thirdparty/triton-ascend` 内部还有自己的 vendor `AscendNPU-IR` submodule，已经指向 `submodules/ascendnpu-ir-triton-vendor`。workspace 根目录的 `thirdparty/AscendNPU-IR` 用于提供 `tools/hivm_to_llvm.py` 和可构建的 `bishengir-opt/mlir-translate` 工具。

## 架构关系

端到端路径如下：

```text
Triton Python tutorial / acceptance harness
  -> Triton JIT
  -> AscendBackend(cpu, arch=riscv64-qemu)
  -> TTIR
  -> TTAdapter / Linalg
  -> HFusion / HIVM
  -> AscendNPU-IR lower-for-cpu-runner-pipeline
  -> LLVM dialect MLIR
  -> LLVM IR
  -> llc RISC-V asm/object
  -> clang/lld static RISC-V ELF
  -> qemu-riscv64 guest runner
  -> copy output buffers back to torch tensors
  -> compare with torch/reference output
```

关键点是：RISC-V 路径没有绕过 AscendNPU-IR，而是复用 Triton Ascend 已有 TTAdapter/HFusion/HIVM lowering，再新增一条 HIVM 到 LLVM/RISC-V 的 CPU runner lowering 和 QEMU runtime。

## 一键脚本

### `setup-workspace.sh`

初始化 submodule、创建兼容 symlink，并执行 Triton Ascend editable install：

```bash
./scripts/setup-workspace.sh
```

常用变量：

```bash
JOBS=32 ./scripts/setup-workspace.sh
INIT_HEAVY_SUBMODULES=0 ./scripts/setup-workspace.sh
SKIP_PIP_INSTALL=1 ./scripts/setup-workspace.sh
PYTHON=python3.12 ./scripts/setup-workspace.sh
```

`INIT_HEAVY_SUBMODULES=0` 会跳过 `qemu` 和 `llvm-project` 这类大 submodule，适合系统里已经安装了 QEMU/LLVM 的机器。

### `build-workspace.sh`

构建 AscendNPU-IR 工具并安装 Triton Ascend：

```bash
./scripts/build-workspace.sh
```

默认行为：

```text
AscendNPU-IR build dir     build/ascendnpu-ir
AscendNPU-IR install dir   install/ascendnpu-ir-pinned
build type                 Release
Python install             pip install -e triton-ascend/python
```

常用变量：

```bash
JOBS=32 BUILD_TYPE=Debug ./scripts/build-workspace.sh
BUILD_ASCENDNPU_IR=0 ./scripts/build-workspace.sh
BUILD_QEMU=1 ./scripts/build-workspace.sh
```

`BUILD_QEMU=1` 会从 `thirdparty/qemu` 编译 `riscv64-linux-user` 并安装到 `install/qemu`。如果系统已经有 `qemu-riscv64`，通常不需要编译 QEMU。

### `test-workspace.sh`

跑核心 acceptance smoke：

```bash
./scripts/test-workspace.sh
```

默认覆盖：

```text
vecadd      compile + RISC-V ELF + QEMU execute + accuracy
softmax     compile + RISC-V ELF + QEMU execute + accuracy
gemm        scalar-cell correctness smoke
flash attn  auto: 仅 CUDA frontend 可用时运行
```

常用变量：

```bash
RUN_FLASH_ATTN=1 ./scripts/test-workspace.sh
RUN_FLASH_ATTN=0 ./scripts/test-workspace.sh
RUN_TUTORIALS=1 ./scripts/test-workspace.sh
```

FlashAttention 的 Python/frontend reference 仍依赖 CUDA tensor；被验证的 kernel 本身会生成 RISC-V ELF 并由 QEMU 执行。

## Tutorial 运行方法

这些 tutorial 默认走 RISC-V/QEMU smoke path：

```bash
python triton-ascend/python/tutorials/01-vector-add.py
python triton-ascend/python/tutorials/02-fused-softmax.py
python triton-ascend/python/tutorials/03-matrix-multiplication.py
python triton-ascend/python/tutorials/06-fused-attention.py
```

它们会打印：

```python
print(output_torch)
print(output_triton)
print(f"The maximum difference between torch and triton is {max_diff}")
```

要切回原始 CUDA tutorial：

```bash
python triton-ascend/python/tutorials/01-vector-add.py --cuda-tutorial
TRITON_TUTORIAL_BACKEND=cuda python triton-ascend/python/tutorials/01-vector-add.py
```

## 直接 acceptance 命令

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

大 block 自动 sub-tile：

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

当前 GEMM 是 correctness-first scalar-cell smoke，证明 GEMM 语义可以通过 RISC-V/QEMU 路径编译、执行和校验；高性能 tiled `tl.dot` 是后续工作。

### FlashAttention forward

```bash
python scripts/run_flashattn_forward_acceptance.py \
  --flash-attn-root flash-attention \
  --artifact-dir artifacts/flashattn-forward-run \
  --print-results
```

partitioned head-axis smoke：

```bash
python scripts/run_flashattn_forward_acceptance.py \
  --flash-attn-root flash-attention \
  --artifact-dir artifacts/flashattn-forward-partition-run \
  --partition-workers 2 \
  --partition-axis 0 \
  --partition-arg-names '["Q","K","V","Out","Lse","TMP"]'
```

## 重要环境变量

后端选择：

```bash
export TRITON_ACTIVE_BACKEND=ascend
export TRITON_CPU_BACKEND_ARCH=riscv64-qemu
```

RISC-V target 默认 feature：

```text
+m,+a,+f,+d,+c,+v,+zvl128b,+zfh,+zvfh
```

手动覆盖：

```bash
TRITON_CPU_TARGET_FEATURES='+m,+a,+f,+d,+c,+v,+zvl128b,+zfh,+zvfh' \
python triton-ascend/python/tutorials/01-vector-add.py
```

HIVM IR / LLVM IR / RISC-V ASM stdout dump：

```bash
TRITON_RISCV_DUMP_HIVM_IR=1 python triton-ascend/python/tutorials/01-vector-add.py
TRITON_RISCV_DUMP_LLVM_IR=1 python triton-ascend/python/tutorials/01-vector-add.py
TRITON_RISCV_DUMP_ASM=1 python triton-ascend/python/tutorials/01-vector-add.py
```

同时打开：

```bash
TRITON_RISCV_DUMP_HIVM_IR=1 \
TRITON_RISCV_DUMP_LLVM_IR=1 \
TRITON_RISCV_DUMP_ASM=1 \
python triton-ascend/python/tutorials/01-vector-add.py
```

QEMU 控制：

```bash
TRITON_QEMU_EXECUTABLE=/path/to/qemu-riscv64
TRITON_QEMU_SYSROOT=/usr/riscv64-linux-gnu
TRITON_QEMU_CPU=max
TRITON_QEMU_STACK_SIZE=33554432
TRITON_QEMU_GUEST_TRACE=1
TRITON_QEMU_SAVE_SUCCESS_ARTIFACTS=1
```

partition 控制：

```bash
TRITON_QEMU_PARTITION_WORKERS=2
TRITON_QEMU_PARTITION_AXIS=0
TRITON_QEMU_PARTITION_ARG_INDICES='[0,1,2]'
TRITON_QEMU_PARTITION_ARG_NAMES='["Q","K","V","Out","Lse","TMP"]'
TRITON_QEMU_PARTITION_DEPENDENCIES='[[0,1]]'
TRITON_QEMU_PARTITION_LINKAGES='[...]'
```

向量宽度和 vecadd tile：

```bash
TRITON_CPU_RISCV_VECTORIZE_WIDTH=8
TRITON_VECADD_BLOCK_SIZE_SUB=128
TRITON_VECADD_MAX_TILE_BYTES=512
TRITON_VECADD_DTYPE=float16
```

正常情况下不需要手动设置 `TRITON_CPU_RISCV_VECTORIZE_WIDTH`。后端会根据 `+v/+zvl*`、element bitwidth、`+zfh/+zvfh` 自动选择一个保守宽度。

## 产物和日志

每个 kernel 的 artifact leaf 会包含：

```text
kernel.ttir.mlir
kernel.ttadapter.mlir
kernel.hivm.mlir
kernel.llvm.mlir
kernel.ll
kernel.s
kernel.o
kernel.elf
kernel.disasm
metadata.json
partition0_qemu_run.json
```

`partition*_qemu_run.json` 证明实际执行发生在 QEMU：

```json
{
  "executed_by_qemu": true,
  "status": "passed",
  "returncode": 0,
  "qemu_executable": "qemu-riscv64",
  "command": ["qemu-riscv64", "-L", "...", "kernel.elf", "..."],
  "grid": [1, 1, 1]
}
```

查看运行日志：

```bash
find artifacts -name 'partition*_qemu_run.json' -print -exec cat {} \;
```

失败 artifact 可重放：

```bash
python scripts/replay_qemu_artifact.py path/to/artifact/hash
```

## 当前功能状态

```text
vecadd          可编译，可生成 RISC-V ELF，可 QEMU 执行，精度正确，有 RVV 指令证据
softmax         可编译，可生成 RISC-V ELF，可 QEMU 执行，精度正确
GEMM            scalar-cell smoke 可编译/执行/精度正确，高性能 tiled GEMM 待做
FlashAttention  official forward noncausal/causal 可编译/执行/精度通过
```

vecadd 的大 block 会自动切成 sub-tile，避免一次性 bufferization 过大。softmax 和 FlashAttention 依赖 AscendNPU-IR 中新增/扩展的 row-wise reduction vectorization。FlashAttention 还验证了 public `riscv64-qemu` launch path 和 partition metadata。

## 主要修改位置

`triton-ascend`：

```text
third_party/ascend/backend/compiler.py
third_party/ascend/backend/cpu_driver.py
third_party/ascend/backend/utils.py
third_party/ascend/backend/riscv_guest_*.c
third_party/ascend/backend/riscv_guest_*.S
python/tutorials/01-vector-add.py
python/tutorials/02-fused-softmax.py
python/tutorials/03-matrix-multiplication.py
python/tutorials/06-fused-attention.py
```

`AscendNPU-IR`：

```text
tools/hivm_to_llvm.py
bishengir/lib/ExecutionEngine/ExecutionEnginePipelines.cpp
bishengir/include/bishengir/ExecutionEngine/Passes.h
bishengir/lib/Dialect/MemRef/IR/MemRefImpl.cpp
bishengir/lib/Dialect/HFusion/Transforms/ConvertGenericToNamedOp.cpp
```

workspace harness：

```text
scripts/run_vecadd_acceptance.py
scripts/run_softmax_acceptance.py
scripts/run_gemm_acceptance.py
scripts/run_flashattn_forward_acceptance.py
scripts/run_partitioned_qemu_smoke.py
scripts/replay_qemu_artifact.py
scripts/setup-workspace.sh
scripts/build-workspace.sh
scripts/test-workspace.sh
```
