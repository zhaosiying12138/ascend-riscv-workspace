# 把 AscendNPU-IR 接到 RISC-V/QEMU 后端

这轮工作的核心目标不是写一个玩具 codegen，而是把 Ascend Triton 已有的编译链真正接到一个公开可复现的 RISC-V 执行路径上：Triton kernel 经过 AscendNPU-IR/HIVM lowering，生成 LLVM IR、RISC-V 汇编和 ELF，再由 `qemu-riscv64` 执行，最后把输出 tensor 拷回 Python 侧做数值校验。

现在用户侧可以直接跑 tutorial：

```bash
python triton-ascend/python/tutorials/01-vector-add.py
python triton-ascend/python/tutorials/02-fused-softmax.py
python triton-ascend/python/tutorials/03-matrix-multiplication.py
python triton-ascend/python/tutorials/06-fused-attention.py
```

这些命令默认进入 RISC-V/QEMU smoke path。原始 CUDA tutorial 逻辑仍然保留，可以用 `--cuda-tutorial` 或 `TRITON_TUTORIAL_BACKEND=cuda` 切回去。

## 整体架构

完整链路可以概括成下面这条 pipeline：

```text
Triton Python tutorial
  -> Triton JIT
  -> AscendBackend(cpu, arch=riscv64-qemu)
  -> TTIR
  -> TTAdapter/Linalg
  -> HFusion/HIVM
  -> AscendNPU-IR CPU runner lowering
  -> LLVM dialect MLIR
  -> LLVM IR
  -> llc RISC-V asm/object
  -> clang/lld static RISC-V ELF
  -> qemu-riscv64 guest runner
  -> tensor write-back + torch reference check
```

这里最关键的设计点是：RISC-V 路径没有绕过 AscendNPU-IR，而是复用了 Ascend 后端已经能生成的 TTAdapter/HFusion/HIVM，再新增一条面向 CPU runner 的 HIVM lowering 和 RISC-V runtime。

## 编译入口

主要入口在 `triton-ascend/third_party/ascend/backend/compiler.py`。

当环境变量 `TRITON_CPU_BACKEND_ARCH=riscv64-qemu` 生效时，`CPUOptions` 会自动选择 RISC-V 目标参数：

```text
target_triple = riscv64-unknown-linux-gnu
target_cpu = generic-rv64
target_features = +m,+a,+f,+d,+c,+v,+zvl128b,+zfh,+zvfh
target_abi = lp64d
target_data_layout = e-m:e-p:64:64-i64:64-i128:128-n32:64-S128
binary_ext = cpuelf
```

这意味着 Python 用户不需要手动填写 `vectorize-width=8` 这类参数，也不需要手动选择 ELF 输出格式。只要进入 `riscv64-qemu` backend，编译器就会沿着 RISC-V target 走到 ELF。

`AscendBackend.add_stages()` 里对 CPU 后端新增了 RISC-V 分支：

```text
ttir
  -> ttadapter
  -> hivm
  -> llir
  -> cpuasm
  -> cpuelf
```

其中 `hivm -> llir` 是 RISC-V 路径的核心差异。普通 host CPU fallback 以前走 Linalg 直接降 LLVM；现在 RISC-V 路径走 `hivm_to_llir()`，先把 HIVM 交给 AscendNPU-IR 的 CPU runner pipeline，再翻译成 LLVM IR。

## AscendNPU-IR 到 LLVM IR

新增的桥接脚本是 `AscendNPU-IR/tools/hivm_to_llvm.py`。它负责把 `kernel.hivm.mlir` 交给 `bishengir-opt`：

```bash
bishengir-opt kernel.hivm.mlir \
  --lower-for-cpu-runner-pipeline="target-triple=... data-layout=... target-features=... riscv-vectorize-width=..." \
  -o kernel.llvm.mlir
```

随后再调用：

```bash
mlir-translate --allow-unregistered-dialect kernel.llvm.mlir --mlir-to-llvmir -o kernel.ll
```

这个脚本做了三件重要的事。

第一，它把 RISC-V target 信息传入 AscendNPU-IR lowering pipeline，包括 triple、data layout、CPU、feature、ABI。这样最后的 LLVM module 和 LLVM function 都带有正确的 RISC-V target 属性，`llc` 不会按 host target 错误生成代码。

第二，它在 Python 侧自动推断 `riscv-vectorize-width`。启发式很保守：解析 `+zvl128b` 这类 feature，读取 HIVM 中 tensor element bitwidth，然后选择不超过一个最小 VLEN 的 power-of-two lane 数。对 fp16，如果没有同时打开 `zfh` 和 `zvfh`，会退回 scalar width，避免半精度软浮点调用把 RVV 寄存器压力放大。

第三，它清理 lowering 后残留的 `hacc.*` host-only attribute。`mlir-translate` 不接受这些未注册 attribute，清理后 LLVM dialect MLIR 才能稳定翻译成 LLVM IR。

## AscendNPU-IR CPU Runner Pipeline

主要实现位于 `AscendNPU-IR/bishengir/lib/ExecutionEngine/ExecutionEnginePipelines.cpp`，pipeline 注册名是 `lower-for-cpu-runner-pipeline`。

这条 pipeline 的作用是把 HIVM 降到一个普通 CPU runner 能执行的 LLVM dialect：

```text
ConvertHIVMToUpstream
  -> tensor.concat decomposition
  -> one-shot bufferization
  -> buffer deallocation
  -> bufferization-to-memref
  -> annotation lowering
  -> memref metadata expansion
  -> linalg/affine/vector lowering
  -> scf/cf/arith/math/memref/func to LLVM
  -> attach LLVM target triple/features/ABI
```

这里做了两个 RISC-V 专用增强。

第一个增强是 affine/vector lowering。当 target 是 `riscv64` 且打开 `+v` 时，pipeline 不再直接 `convert-linalg-to-loops`，而是先做 `convert-linalg-to-affine-loops`，再用 `affine-vectorize` 生成 fixed-width vector IR。后续 `convert-vector-to-llvm` 会把这些 vector op 交给 LLVM RISC-V 后端，最终产生 RVV 指令。

第二个增强是 row-wise reduction vectorization。普通 reduction 很容易在 lowering 后变成纯 scalar loop，所以新增了 `RiscvVectorizeRowWiseReductionsPass`。它识别 rank-2 到 rank-1 的 row-wise `linalg.reduce`，目前支持 `add` 和 `maxnumf`，并重写成：

```text
vector.transfer_read
  -> vector add/max
  -> vector.reduction
  -> memref.store
```

这对 softmax 和 FlashAttention 这类大量依赖 max/sum reduction 的 kernel 很关键。它不是通用 cost model，但它把最容易退化成 scalar 的热点 reduction 明确拉回 RVV 路径。

## 从 LLVM IR 到 RISC-V ELF

`compiler.py` 里的 `llir_to_cpuasm()` 和 `cpuasm_to_cpuelf()` 负责后半段。

`llir_to_cpuasm()` 会先通过 `llvm-link` 处理 LLVM IR。RISC-V 路径不再链接 AArch64 的 `libclc` bitcode，而是直接把 kernel LLVM IR 交给 `llc`：

```text
llc -mtriple riscv64-unknown-linux-gnu \
    -mcpu generic-rv64 \
    -mattr +m,+a,+f,+d,+c,+v,+zvl128b,+zfh,+zvfh \
    -target-abi lp64d
```

它会输出：

```text
kernel.o
kernel.s
```

`cpuasm_to_cpuelf()` 再把 `kernel.s` 和自动生成的 guest runner C 源码一起交给 RISC-V clang/lld：

```text
clang --target=riscv64-unknown-linux-gnu \
      -fuse-ld=lld \
      -nostdlib -nostartfiles -static \
      -march=rv64gcv_zvl128b_zfh_zvfh \
      -mabi=lp64d \
      guest_runner.c kernel.s \
      -o kernel.elf
```

最终产物包括：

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
```

这些文件都会按 kernel hash 写入 artifact 目录，方便复现和定位。

## Guest Runner 和 ABI 打包

RISC-V ELF 不是裸 kernel 汇编。它包含一个自动生成的 guest runner，主要逻辑在 `triton-ascend/third_party/ascend/backend/cpu_driver.py`。

Python 侧 launch 时会把每个 tensor 参数写成二进制 buffer，把 scalar 参数写进 `meta.bin`，然后构造命令：

```text
qemu-riscv64 [-cpu ...] [-L sysroot] kernel.elf meta.bin grid_x grid_y grid_z arg0.bin arg1.bin ...
```

guest runner 启动后做这些事：

- 读取 `meta.bin`，恢复 tensor size、scalar bit pattern 和 grid。
- 为每个 pointer 参数加载对应 `arg*.bin`。
- 按 HIVM function signature 构造 memref descriptor。
- 处理 hidden memref，例如 `workspace` 和 `sync_block_lock`。
- 处理特殊 scalar，例如 `ffts_base_address`。
- 根据 grid 循环调用 kernel。
- kernel 返回后把输出 buffer 写回原来的 `arg*.bin`。

这里最重要的修正是 explicit HIVM ABI。HIVM lowering 后的函数签名不一定等同于用户 Triton signature：中间可能多出 hidden memref、workspace、sync lock、特殊 scalar 和 launch grid 参数。`compiler.py` 中的 `_record_riscv_explicit_hivm_launcher_abi()` 会解析 HIVM function 参数，把每个 ABI slot 记录成 metadata：

```text
visible_memref
hidden_memref
user_scalar
special
launch
```

`cpu_driver.py` 再根据这个 ABI metadata 生成 guest runner 的 C 函数声明和调用实参。这样 FlashAttention 这种真实 kernel 不会因为“Python 参数顺序”和“HIVM 实际 ABI”不一致而崩溃。

## QEMU Runtime

`make_riscv_qemu_launcher()` 是 runtime 入口。它把 Triton runtime 的 launch 调用改成 QEMU 执行：

```text
Triton launch
  -> materialize or compile kernel.elf
  -> stage tensor/scalar args
  -> run qemu-riscv64
  -> check return code
  -> copy output buffers back to torch tensors
```

每次 QEMU 执行都会写一个日志：

```text
partition0_qemu_run.json
```

里面记录：

```json
{
  "executed_by_qemu": true,
  "status": "passed",
  "returncode": 0,
  "qemu_executable": "qemu-riscv64",
  "command": ["qemu-riscv64", "-L", "...", "kernel.elf", "..."],
  "kernel_elf": ".../kernel.elf",
  "grid": [1, 1, 1],
  "qemu_stack_size": 33554432,
  "stdout": "",
  "stderr": ""
}
```

这解决了一个很实际的问题：以前“是否真的通过 QEMU 执行”只能靠代码路径推断，现在 artifact 里有直接证据。

## Partition 支持

QEMU runtime 还支持简单 partition execution。相关 metadata 通过环境变量或 harness 参数传入：

```text
TRITON_QEMU_PARTITION_WORKERS
TRITON_QEMU_PARTITION_AXIS
TRITON_QEMU_PARTITION_ARG_INDICES
TRITON_QEMU_PARTITION_ARG_NAMES
TRITON_QEMU_PARTITION_DEPENDENCIES
TRITON_QEMU_PARTITION_LINKAGES
```

runtime 会生成 `partition_plan.json`，把输入 tensor 沿指定 axis 切分成多个 worker。对于有依赖的 partition，会先拓扑排序成 wave，再按 wave 并行执行。linkage 用来表达 producer partition 的输出要拷给 consumer partition 的输入。

目前这套机制已经能跑 FlashAttention 的 head-axis partition smoke，也能对不合法 partition metadata 生成 deterministic rejection artifact。

## RVV、寄存器压力和 block 切分

vecadd 的大 block 情况单独做了处理。`scripts/run_vecadd_acceptance.py` 里引入了 `BLOCK_SIZE_SUB`，kernel 内部把一个很大的 logical block 切成多个 sub-tile：

```text
for sub_block_start in tl.range(0, BLOCK_SIZE, BLOCK_SIZE_SUB):
    load sub tile
    add
    store sub tile
```

`BLOCK_SIZE_SUB` 默认根据 dtype、target feature 和一个保守的 tile byte 上限推导。这样用户可以给大 `BLOCK_SIZE`，但实际 bufferization 不会一次性制造巨大临时 tensor，避免明显的寄存器/栈压力。

向量宽度同样走自动推导，而不是让用户手填。当前不是完整 MLIR cost model，而是实用启发式：

- 解析 `+v`、`+zvl128b`、`+zfh`、`+zvfh`。
- 根据 element bitwidth 计算一个不超过最小 VLEN 的 lane 数。
- 向下取 power-of-two。
- fp16 在无 `zfh/zvfh` 时退回 scalar，避免软浮点 libcall 造成过量 spill。

对当前目标，默认 feature 是：

```text
+m,+a,+f,+d,+c,+v,+zvl128b,+zfh,+zvfh
```

这套设置已经能让 vecadd 的最终 disassembly 出现 RVV load/add/store，例如 `vle16.v`、`vfadd.vv`、`vse16.v`。

## Dump 和调试能力

为了让调试更接近原生 backend，新增了两个环境变量：

```bash
TRITON_RISCV_DUMP_LLVM_IR=1
TRITON_RISCV_DUMP_ASM=1
```

打开后，编译阶段会把 `kernel.ll` 或 `kernel.s` 直接打印到 stdout：

```bash
TRITON_RISCV_DUMP_LLVM_IR=1 \
TRITON_RISCV_DUMP_ASM=1 \
python triton-ascend/python/tutorials/01-vector-add.py
```

同时，artifact 目录依然会保存完整中间产物。stdout dump 只做用户交互展示，不替代 artifact。

另一个调试开关是：

```bash
TRITON_QEMU_GUEST_TRACE=1
```

它会让 guest runner 输出 program id、参数加载、memref 等更底层的 trace。对于定位 guest ABI 或 QEMU 崩溃很有用。

## Tutorial 和 Acceptance Harness

为了让使用体验像原生 Triton backend，tutorial 默认调用 RISC-V/QEMU smoke harness，并打印：

```python
print(output_torch)
print(output_triton)
print(f"The maximum difference between torch and triton is {max_diff}")
```

覆盖的入口包括：

```text
triton-ascend/python/tutorials/01-vector-add.py
triton-ascend/python/tutorials/02-fused-softmax.py
triton-ascend/python/tutorials/03-matrix-multiplication.py
triton-ascend/python/tutorials/06-fused-attention.py
```

直接 harness 在根目录 `scripts/` 下：

```text
scripts/run_vecadd_acceptance.py
scripts/run_softmax_acceptance.py
scripts/run_gemm_acceptance.py
scripts/run_flashattn_forward_acceptance.py
scripts/run_partitioned_qemu_smoke.py
scripts/replay_qemu_artifact.py
```

`replay_qemu_artifact.py` 的作用是拿失败时保存的 `kernel.elf`、`meta.bin` 和 `arg*.bin` 重新跑 QEMU，避免每次调试都重新编译。

## 四个算子的状态

`vecadd` 已经完整闭环。它能生成 RISC-V ELF，能在 QEMU 下执行，结果 bit-exact，并且汇编中能看到 RVV 指令。大 block 会自动切成 sub-tile，避免 bufferization 和寄存器压力失控。

`softmax` 已经跑通。当前 smoke kernel 使用二维 row-wise 形式，让 reduction 保持 rank-1 输出，配合 row-wise reduction vectorization 可以稳定编译、执行并和 CPU reference 对齐。

`GEMM` 目前是 correctness-first 的 scalar-cell smoke。它证明 GEMM 语义能通过 RISC-V/QEMU 路径完成编译、执行和精度校验，但还不是高性能 tiled `tl.dot` 版本。下一步应把 tiled GEMM 的 lowering 和 RVV/矩阵热点优化接上。

`FlashAttention` 使用官方 FlashAttention forward 入口。noncausal 和 causal accepted cases 都能生成 ELF、通过 QEMU 执行，并在误差阈值内通过。为了让 tutorial 输出稳定，输入 seed 固定，避免 near-zero reference 导致相对误差偶发放大。

## 重要修改清单

核心编译接入：

- `triton-ascend/third_party/ascend/backend/compiler.py`：新增 RISC-V target defaults、CPUOptions 环境变量、RISC-V stage pipeline、artifact emission、LLVM IR/ASM stdout dump、HIVM explicit ABI metadata、ELF 产物生成。
- `AscendNPU-IR/tools/hivm_to_llvm.py`：新增 HIVM 到 LLVM dialect/LLVM IR 的桥接脚本，自动推断 RISC-V vector width，并清理 host-only attribute。
- `AscendNPU-IR/bishengir/lib/ExecutionEngine/ExecutionEnginePipelines.cpp`：新增/扩展 `lower-for-cpu-runner-pipeline`，支持 RISC-V vector target、row-wise reduction vectorization、target triple/features/ABI 注入。
- `AscendNPU-IR/bishengir/include/bishengir/ExecutionEngine/Passes.h`：为 CPU runner pipeline 增加 target 和 `riscv-vectorize-width` 选项。

核心 runtime：

- `triton-ascend/third_party/ascend/backend/cpu_driver.py`：新增 RISC-V/QEMU launcher、guest runner 生成、tensor/scalar staging、QEMU 执行、输出写回、partition plan、QEMU run log、artifact replay 支撑。
- `triton-ascend/third_party/ascend/backend/riscv_guest_*.c` 和 `.S`：提供无硬件半精度路径所需的 guest helper。

测试和用户入口：

- `scripts/run_vecadd_acceptance.py`：vecadd end-to-end harness，包含 RVV evidence、自动 sub-tile、tensor 打印和 artifact summary。
- `scripts/run_softmax_acceptance.py`：row-wise softmax smoke。
- `scripts/run_gemm_acceptance.py`：scalar-cell GEMM smoke。
- `scripts/run_flashattn_forward_acceptance.py`：官方 FlashAttention forward noncausal/causal acceptance 和 partition 参数透传。
- `triton-ascend/python/tutorials/*.py`：tutorial 默认走 RISC-V/QEMU smoke，保留 CUDA fallback。
- `README.md`：补充安装、测试、dump、QEMU log 和各算子运行方法。

## 当前限制

GEMM 还不是高性能实现。现在的 scalar-cell smoke 是为了先证明端到端链路和数值正确，下一步需要推进 tiled `tl.dot` lowering。

FlashAttention 的 Python/frontend 侧仍依赖官方 FlashAttention 环境和 CUDA tensor 来构造输入与 reference，但被测试的 kernel 产物是 RISC-V ELF，执行发生在 QEMU。

向量宽度选择目前是保守启发式，不是完整寄存器压力 cost model。它已经避免了最明显的 over-bufferization 和 spill 风险，但后续可以接入更细的 MLIR cost model 或基于 liveness 的寄存器压力估计。

## 结果

这轮接入后，Ascend Triton CPU backend 已经具备一条可观察、可复现的 RISC-V 路径：能生成 TTIR/HIVM/LLVM IR/RISC-V asm/object/ELF，能通过 QEMU 执行，能打印 tensor 和最大误差，能留下 QEMU 运行日志，也能对 FlashAttention 这样的真实 kernel 做官方 forward acceptance。

最重要的变化是用户体验：不需要手动找 ELF，不需要手动拼 QEMU 命令，也不需要手工设置 vector width。执行 tutorial，就能看到从 Triton 到 RISC-V/QEMU 的完整结果。
