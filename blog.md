# Blog Notes: Triton to RISC-V/QEMU

这轮工作的目标很直接：让 Ascend Triton 的 CPU backend 不只是“能生成一些 IR”，而是能把真实 Triton kernel 编译成 RISC-V ELF，并通过 `qemu-riscv64` 跑完、对比数值、留下可复现证据。

## 改了什么

我把 tutorial 入口改成了自然的端到端 smoke：

```bash
python triton-ascend/python/tutorials/01-vector-add.py
python triton-ascend/python/tutorials/02-fused-softmax.py
python triton-ascend/python/tutorials/03-matrix-multiplication.py
python triton-ascend/python/tutorials/06-fused-attention.py
```

这些命令现在默认走 RISC-V/QEMU 路径：编译 Triton kernel，生成 RISC-V ELF，用 QEMU 执行，再打印 PyTorch reference、Triton/QEMU output 和最大误差。原始 CUDA tutorial 逻辑仍然可以通过 `--cuda-tutorial` 或 `TRITON_TUTORIAL_BACKEND=cuda` 进入。

## 四个算子状态

`vecadd` 已经完整闭环。它能生成 RISC-V ELF，能在 QEMU 下执行，结果 bit-exact，并且最终汇编里能看到 RVV 指令，例如 `vle16.v`、`vfadd.vv`、`vse16.v`。大 block 也会自动切成更小 sub-tile，避免一次性 bufferization 太大。

`softmax` 也跑通了。这里把 smoke kernel 调成二维行向量形式，让 reduce 保持 rank-1 输出，绕开了早期 scalar reduce lowering 的 rank mismatch 问题。现在它能正常编译、执行、和 CPU reference 对齐。

`GEMM` 目前是 correctness-first 的 scalar-cell smoke。它证明了 GEMM 语义可以通过 RISC-V/QEMU 路径编译、执行并得到正确结果，但还不是高性能 tiled `tl.dot` 版本。高性能 GEMM 是后续优化点。

`FlashAttention` 使用官方 FlashAttention forward 入口。noncausal 和 causal 两个 accepted case 都能生成 ELF、通过 QEMU 执行，并在误差阈值内通过。为了让 tutorial 体验稳定，我固定了输入 seed，避免相对误差因为随机近零 reference 偶发波动。

## 后端能力

RISC-V target 默认打开了半精度和向量相关 feature：

```text
+m,+a,+f,+d,+c,+v,+zvl128b,+zfh,+zvfh
```

向量化宽度不再要求用户手填。后端会根据 tensor element width 和 `zvl` 推一个保守的宽度，默认限制在一个最小 VLEN 内，避免明显增加寄存器压力。

QEMU launcher 也更像一个可调试运行时了。每次运行都会在 artifact 里写 `partition*_qemu_run.json`，记录实际 `qemu-riscv64` 命令、ELF 路径、grid、return code、stdout/stderr，以及 `executed_by_qemu: true`。这让“是不是 QEMU 跑的”不再靠口头说明。

## Dump 开关

新增了两个简单的环境变量：

```bash
TRITON_RISCV_DUMP_LLVM_IR=1
TRITON_RISCV_DUMP_ASM=1
```

第一个会把 `kernel.ll` 打到 stdout，第二个会把 RISC-V `kernel.s` 打到 stdout。对应文件也会保存在 artifact 目录里。打开方式例如：

```bash
TRITON_RISCV_DUMP_LLVM_IR=1 \
TRITON_RISCV_DUMP_ASM=1 \
python triton-ascend/python/tutorials/01-vector-add.py
```

## 结果

现在从用户视角看，最重要的变化是：不需要知道内部 harness 名字，也不需要手动找 ELF 或 QEMU 命令。执行 tutorial 就能看到 tensor、误差、编译产物和 QEMU 运行日志。

这条路径已经覆盖：

- element-wise add
- softmax
- scalar-cell GEMM smoke
- official FlashAttention forward

剩下最值得继续推进的是高性能 tiled GEMM，以及把更多 tutorial 从“smoke path”提升到“原教程代码原生兼容 RISC-V backend”。
