# MLIR/HIVM 到 RISC-V/QEMU 的后端接入记录

这篇记录只讲编译器中间层：我不是绕开 AscendNPU-IR 直接写一个 RISC-V codegen，而是把 Triton Ascend 已有的 MLIR lowering 接到一条新的 CPU runner/RISC-V lowering pipeline 上。

最终链路是：

```text
Triton Python
  -> TTIR
  -> TTAdapter / Linalg
  -> HFusion
  -> HIVM
  -> upstream MLIR dialects
  -> LLVM dialect MLIR
  -> LLVM IR
  -> LLVM RISC-V backend
  -> RISC-V ELF
  -> qemu-riscv64
```

其中核心修改集中在三层：

```text
triton-ascend/third_party/ascend/backend/compiler.py
  负责 Triton Ascend 编译 stage 编排，把 CPU backend 的 RISC-V path 接到 HIVM。

AscendNPU-IR/tools/hivm_to_llvm.py
  负责把 HIVM MLIR 送进 AscendNPU-IR 的 CPU runner pipeline，并生成 LLVM dialect MLIR / LLVM IR。

AscendNPU-IR/bishengir/lib/ExecutionEngine/ExecutionEnginePipelines.cpp
  负责真正的 MLIR pass pipeline：HIVM -> upstream dialect -> bufferization -> vector/affine/linalg -> LLVM。
```

## Triton Ascend 编译 stage

入口在：

```text
thirdparty/triton-ascend/third_party/ascend/backend/compiler.py
```

原来的 CPU backend 更像 host-side fallback；我把它扩成 `riscv64-qemu` target。`CPUOptions.__post_init__()` 根据：

```bash
TRITON_CPU_BACKEND_ARCH=riscv64-qemu
```

自动设置：

```text
target_triple       = riscv64-unknown-linux-gnu
target_cpu          = generic-rv64
target_features     = +m,+a,+f,+d,+c,+v,+zvl128b,+zfh,+zvfh
target_abi          = lp64d
target_data_layout  = e-m:e-p:64:64-i64:64-i128:128-n32:64-S128
binary_ext          = cpuelf
```

这样 RISC-V target 信息从 Triton backend options 一直传到 AscendNPU-IR 和 LLVM。

CPU backend 的 stage 被整理成：

```text
ttir
  -> ttadapter
  -> hivm
  -> llir
  -> cpuasm
  -> cpuelf
```

关键是 `add_stages()` 里这段分支：

```python
stages["ttadapter"] = lambda src, metadata: ttir_to_linalg(...)
stages["hivm"] = lambda src, metadata: ttadapter_to_hivm(...)
if _is_riscv_target(options):
    stages["llir"] = lambda src, metadata: hivm_to_llir(...)
else:
    stages["llir"] = lambda src, metadata: linalg_to_llir(...)
```

也就是说 RISC-V path 不走旧的 `linalg_to_llir()`，而是先保留到 HIVM，再调用 `hivm_to_llir()`。

## TTAdapter 到 HIVM

`ttadapter_to_hivm()` 做两步：

```text
TTAdapter MLIR
  -> --lower-hfusion-pipeline
  -> lower_hfusion.mlir
  -> --convert-to-hivm-pipeline
  -> kernel.hivm.mlir
```

源码位置：

```text
thirdparty/triton-ascend/third_party/ascend/backend/compiler.py
```

对应逻辑：

```python
bishengir-opt kernel.ttadapter.mlir \
  --lower-hfusion-pipeline=enable-triton-kernel-compile=true \
  -o kernel.lower_hfusion.mlir

bishengir-opt kernel.lower_hfusion.mlir \
  --convert-to-hivm-pipeline=enable-triton-kernel-compile=true \
  -o kernel.hivm.mlir
```

这里还做了一件对 QEMU runtime 很关键的事：解析 HIVM function signature，记录 explicit HIVM ABI。

函数是：

```python
_record_riscv_explicit_hivm_launcher_abi(linalg, hivm, metadata)
```

为什么需要它：HIVM lowering 后的函数参数不等于用户写的 Triton signature。它可能包含：

```text
visible_memref     用户 tensor 参数
hidden_memref      workspace / sync_block_lock
user_scalar        用户 scalar
special            ffts_base_address
launch             grid 参数
```

所以我把 HIVM 实际 ABI 记录进 metadata：

```text
qemu_explicit_abi_args
qemu_total_memref_args
qemu_hidden_memref_args
qemu_pointer_arg_order
qemu_launch_arg_layout = explicit_hivm_grid_only
qemu_launcher_version  = explicit-hivm-abi-v18
```

后面的 QEMU guest runner 根据这份 metadata 构造 memref descriptor 和 kernel 调用实参，否则 FlashAttention 这类真实 kernel 会因为 hidden arg 或参数顺序不匹配直接崩溃。

## HIVM 到 LLVM dialect MLIR

`hivm_to_llvmmlir()` 不在 Python 里手写 lowering，而是调用 AscendNPU-IR 的工具脚本：

```text
thirdparty/AscendNPU-IR/tools/hivm_to_llvm.py
```

调用形式是：

```bash
python3 AscendNPU-IR/tools/hivm_to_llvm.py \
  --input kernel.hivm.mlir \
  --output-llvm-mlir kernel.llvm.mlir \
  --output-llvm-ir kernel.ll \
  --target-triple riscv64-unknown-linux-gnu \
  --data-layout ... \
  --target-cpu generic-rv64 \
  --target-features +m,+a,+f,+d,+c,+v,+zvl128b,+zfh,+zvfh \
  --target-abi lp64d \
  --bishengir-opt .../bishengir-opt \
  --mlir-translate .../mlir-translate
```

这个脚本主要做三件事。

第一，拼 AscendNPU-IR pipeline 参数：

```python
pipeline = [
    "wrapper-name=...",
    "target-triple=...",
    "data-layout=...",
    "target-cpu=...",
    "target-features=...",
    "riscv-vectorize-width=...",
    "target-abi=...",
]
```

然后调用：

```bash
bishengir-opt --lower-for-cpu-runner-pipeline="..."
```

第二，自动推导 `riscv-vectorize-width`。这部分在：

```python
_infer_riscv_vectorize_width(hivm_text, target_features)
```

逻辑是：

```text
解析 target feature: +v / +zvl128b / +zfh / +zvfh
扫描 HIVM tensor element type: f16/f32/i32/...
用 min VLEN / element bits 得到 lane 数
向下取 power-of-two
fp16 如果没有 zfh+zvfh，退回 1，避免软浮点 libcall 导致过量 spill
```

这不是完整寄存器压力 cost model，而是一个保守的、不会明显过度使用寄存器的启发式。

第三，清理 host-only attribute：

```python
strip_hacc_attrs(llvm_mlir)
```

`mlir-translate --mlir-to-llvmir` 不接受一些残留的 `hacc.*` attribute，所以脚本在翻译 LLVM IR 前把它们从 LLVM dialect MLIR 中去掉。

## AscendNPU-IR CPU runner pipeline

真正的 MLIR lowering pipeline 在：

```text
thirdparty/AscendNPU-IR/bishengir/lib/ExecutionEngine/ExecutionEnginePipelines.cpp
```

注册名：

```text
lower-for-cpu-runner-pipeline
```

对应 options 在：

```text
thirdparty/AscendNPU-IR/bishengir/include/bishengir/ExecutionEngine/Passes.h
```

我增加/使用的 option 包括：

```text
target-triple
data-layout
target-cpu
target-features
riscv-vectorize-width
target-abi
```

pipeline 主干是：

```text
CreateHostMain(optional)
  -> ConvertHIVMToUpstream
  -> DecomposeTensorConcat
  -> EmptyTensorToAllocTensor
  -> OneShotBufferize
  -> BufferDeallocation
  -> BufferizationToMemRef
  -> FinalizingBufferize
  -> AnnotationLowering
  -> ExpandStridedMetadata
  -> RISC-V vector path or scalar loop path
  -> ExtendedCanonicalizer
  -> LowerAffine
  -> SCF/CF/Arith/Math/MemRef/Func/Index to LLVM
  -> ReconcileUnrealizedCasts
  -> SetLLVMModuleTargetPass
```

最重要的是前半段：

```cpp
pm.addPass(createConvertHIVMToUpstreamPass());
```

这一步把 HIVM Dialect 中的高层算子降到 upstream MLIR dialect，后面才能走标准的 bufferization、memref、linalg、vector、LLVM dialect lowering。

## RISC-V vector lowering 分支

在 `ExecutionEnginePipelines.cpp` 里我增加了 RISC-V target 判断：

```cpp
bool isRiscvVectorTarget(options) {
  return targetTriple starts_with "riscv64" && targetFeatures contains "+v";
}
```

如果是 RISC-V vector target，就不直接走 scalar：

```cpp
pm.addPass(createConvertLinalgToLoopsPass());
```

而是走：

```cpp
pm.addNestedPass<func::FuncOp>(
    createRiscvVectorizeRowWiseReductionsPass(getRiscvVectorizeWidth(options)));

pm.addPass(createConvertLinalgToAffineLoopsPass());

affine::AffineVectorizeOptions vectorizeOptions;
vectorizeOptions.vectorSizes = {getRiscvVectorizeWidth(options)};
pm.addNestedPass<func::FuncOp>(affine::createAffineVectorize(vectorizeOptions));

VectorTransferToSCFOptions vectorToSCFOptions;
vectorToSCFOptions.setTargetRank(1);
pm.addPass(createConvertVectorToSCFPass(vectorToSCFOptions));
```

这个顺序很重要：

```text
linalg.reduce 先特殊处理
linalg generic 转 affine loop
affine loop vectorize 成 fixed-width vector
vector transfer 降到 scf，但保留 rank-1 vector reduction
最后 convert-vector-to-llvm
```

LLVM RISC-V 后端看到 LLVM vector IR 后，才有机会生成 RVV 指令。

## Row-wise reduction vectorization

softmax 和 attention 的核心热点是 row-wise max/sum。如果直接让 linalg reduce 进通用 lowering，很容易变成纯 scalar loop。为此我加了一个专门的 pass：

```cpp
RiscvVectorizeRowWiseReductionsPass
```

它只匹配很窄的一类 reduction，避免误优化：

```text
linalg::ReduceOp
输入 rank = 2
输出 rank = 1
reduce dimension = 1
element type = f32
reduce size 静态且能被 vectorWidth 整除
combiner 是 arith.addf 或 arith.maxnumf
```

匹配成功后，把 reduction 重写成：

```text
scf.for rows
  vector.transfer_read first vector
  scf.for cols step vectorWidth iter_args(runningVector)
    vector.transfer_read next vector
    arith.addf / arith.maxnumf vector
    scf.yield
  vector.reduction ADD / MAXNUMF
  memref.store scalar result
```

也就是从：

```text
linalg.reduce
```

变成：

```text
vector.transfer_read
vector arithmetic
vector.reduction
```

这样最终 disassembly 中才会出现 FlashAttention/softmax 所需的 vector reduction 证据，而不是只有 scalar loop。

## Target attribute 注入

仅仅生成 LLVM dialect 还不够。LLVM module 和 LLVM function 必须带 RISC-V target 信息，否则 `llc` 可能按 host 或默认 target 处理。

为此我加了：

```cpp
SetLLVMModuleTargetPass
```

它写入 module-level：

```text
llvm.target_triple
llvm.data_layout
```

并给每个 `LLVM::LLVMFuncOp` 写入：

```text
target-cpu
target-features
passthrough target-abi
```

这一步使得后续：

```bash
mlir-translate --mlir-to-llvmir
llc -mtriple riscv64-unknown-linux-gnu -mattr=...
```

拿到的是一致的 RISC-V 目标属性。

## HFusion named op 修正

文件：

```text
thirdparty/AscendNPU-IR/bishengir/lib/Dialect/HFusion/Transforms/ConvertGenericToNamedOp.cpp
```

Triton lowering 中很多 elementwise op 一开始是 `linalg.generic`，后面需要转成 HFusion named op，否则进 HIVM 后会缺少更明确的语义。

我补了 compare/select 的识别：

```cpp
selectComparePredicate(arith::CmpIOp / arith::CmpFOp)
createCompareNamedOp(...)
createSelectNamedOp(...)
```

它把：

```text
arith.cmpi / arith.cmpf
arith.select
```

从 `linalg.generic` body 中提取出来，转成：

```text
hfusion.compare
hfusion.select
```

这对 mask、边界判断、softmax/attention 中的条件选择很重要。没有这一步，部分 generic op 无法被稳定转换到后续 HIVM/LLVM 路径。

## MemRef alias/copy canonicalization 修正

文件：

```text
thirdparty/AscendNPU-IR/bishengir/lib/Dialect/MemRef/IR/MemRefImpl.cpp
```

原来的 copy folding 有一个风险：

```text
copy A -> B
view/subview/reshape B -> B0
copy B0 -> C
```

可以折成：

```text
reshape A -> A0
copy A0 -> C
```

但如果中间存在 alias use 或 memory effect，例如：

```text
copy A -> subview(B)
some_memory_effect(B)
copy subview(B) -> C
```

就不能折叠，否则会改变语义。

我加了：

```cpp
collectAliasClosure(Value root, DenseSet<Value> &closure)
happensBetween(Operation *candidate, Operation *start, Operation *end)
hasInterveningAliasUse(...)
```

它会沿着 `ViewLikeOpInterface` 追踪 alias closure，检查两个 copy 之间是否有相关 alias 的用户。如果有，就拒绝 fold。这是让 bufferization 后的 memref IR 在 QEMU 路径下保持正确性的关键修正。

## HIVM InlineLoadCopy 更保守

文件：

```text
thirdparty/AscendNPU-IR/bishengir/lib/Dialect/HIVM/Transforms/InlineLoadCopy.cpp
```

`InlineLoadCopy` 会把：

```text
hivm.load A -> temp
hivm.copy temp -> B
```

合并成：

```text
hivm.load A -> B
```

但前提是中间没有会影响 `A/temp/B` 的操作。原逻辑对没有 `MemoryEffectOpInterface` 的 unknown op 过于乐观。我改成：如果 unknown op 出现在 load 和 copy 之间，就保守拒绝优化。

核心变化：

```cpp
if (happensAfterLoadBeforeCopy(user, matchedLoad, copyOp)) {
  return true;
}
```

这避免了 HIVM 层提前 inline 导致后续 lowering 的内存语义错乱。

## Build system 修正

HIVM lowering 到 RISC-V 依赖 `bishengir-opt` 能完整构建出来。这里有两类构建修正。

第一类是 HFusion ODS yaml generator：

```text
thirdparty/AscendNPU-IR/bishengir/include/bishengir/Dialect/HFusion/IR/CMakeLists.txt
thirdparty/AscendNPU-IR/bishengir/tools/bishengir-hfusion-ods-gen/CMakeLists.txt
```

修正点是：当 host tool executable 还没有被配置好时，用：

```cmake
$<TARGET_FILE:bishengir-hfusion-ods-yaml-gen>
```

而不是让 custom command 退化成“把 YAML 输入当 executable 执行”。

第二类是 target spec / data layout 编译兼容：

```text
thirdparty/AscendNPU-IR/bishengir/include/bishengir/Dialect/HACC/Utils/Utils.h
thirdparty/AscendNPU-IR/bishengir/tools/bishengir-target-spec-tblgen/TargetSpecGen.cpp
```

这些修正保证 LLVM 20/21 组合下相关工具可以编译，并且 target spec enum 的 `Unknown` case 始终可 stringify。

## 从 LLVM dialect 到 RISC-V

AscendNPU-IR pipeline 输出两个文件：

```text
kernel.llvm.mlir
kernel.ll
```

后面回到 `triton-ascend`：

```text
thirdparty/triton-ascend/third_party/ascend/backend/compiler.py
```

`llir_to_cpuasm()` 做：

```text
llvm-link
llc -filetype=obj -> kernel.o
llc              -> kernel.s
```

RISC-V path 不再链接 AArch64 `libclc`，而是直接用 RISC-V target args：

```text
-mtriple riscv64-unknown-linux-gnu
-mcpu generic-rv64
-mattr +m,+a,+f,+d,+c,+v,+zvl128b,+zfh,+zvfh
-target-abi lp64d
```

`cpuasm_to_cpuelf()` 再把：

```text
kernel.s
guest_runner.c
optional fp16 helper sources
```

交给 clang/lld 生成静态 RISC-V ELF。

## IR dump

为了看清 MLIR pipeline，我新增了一个环境变量：

```bash
TRITON_RISCV_DUMP_HIVM_IR=1
```

它和已有两个 dump 开关并列：

```bash
TRITON_RISCV_DUMP_HIVM_IR=1
TRITON_RISCV_DUMP_LLVM_IR=1
TRITON_RISCV_DUMP_ASM=1
```

实现位置：

```text
thirdparty/triton-ascend/third_party/ascend/backend/compiler.py
```

`_maybe_dump_riscv_codegen_artifact()` 现在会识别：

```python
{
    "kernel.hivm.mlir": "TRITON_RISCV_DUMP_HIVM_IR",
    "kernel.ll": "TRITON_RISCV_DUMP_LLVM_IR",
    "kernel.s": "TRITON_RISCV_DUMP_ASM",
}
```

所以可以直接：

```bash
TRITON_RISCV_DUMP_HIVM_IR=1 \
TRITON_RISCV_DUMP_LLVM_IR=1 \
TRITON_RISCV_DUMP_ASM=1 \
python triton-ascend/python/tutorials/02-fused-softmax.py
```

stdout 会出现带边界的 dump：

```text
===== BEGIN kernel.hivm.mlir (...) =====
...
===== END kernel.hivm.mlir (...) =====
```

同时 artifact 目录仍然保留：

```text
kernel.hivm.mlir
kernel.llvm.mlir
kernel.ll
kernel.s
kernel.elf
kernel.disasm
partition0_qemu_run.json
```

## 为什么这条路能跑 vecadd/softmax/FlashAttention

`vecadd` 主要验证 elementwise lowering：

```text
Triton load/add/store
  -> linalg/HFusion elementwise
  -> HIVM
  -> bufferized memref/vector/LLVM
  -> RVV load/add/store
```

`softmax` 主要验证 row-wise reduction：

```text
max reduction
exp
sum reduction
divide
```

这里依赖 `RiscvVectorizeRowWiseReductionsPass` 把 max/sum 拉回 vector path。

`FlashAttention` 同时验证：

```text
复杂 HFusion/HIVM lowering
hidden memref/workspace ABI
row-wise max/sum reduction
fp16/zfh/zvfh target features
QEMU guest runner 参数打包
```

所以它能通过，说明不是只跑通了一个孤立的 toy kernel，而是 RISC-V path 已经接进了 AscendNPU-IR 的真实 MLIR lowering 主线。

## 当前边界

这套实现的重点是正确性和可复现调试，不是最终性能。

当前 vector width 选择是保守启发式，不是完整寄存器压力模型。它足以避免明显 over-vectorize，但未来可以继续接入更细的 MLIR cost model 或 liveness/spill 估计。

GEMM 目前还是 scalar-cell smoke。它证明 GEMM 语义能走通 HIVM/RISC-V/QEMU，但高性能 tiled `tl.dot` 还需要继续做矩阵核心 lowering 和调度优化。
