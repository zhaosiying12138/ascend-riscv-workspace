// REQUIRES: execution-engine
// RUN: bishengir-opt --lower-for-cpu-runner-pipeline="wrapper-name=wrapper target-triple=riscv64-unknown-linux-gnu data-layout=e-m:e-p:64:64-i64:64-i128:128-n32:64-S128" %s | FileCheck %s

module {
  func.func @kernel(%arg0: tensor<?x5xf16>, %arg1: tensor<?x5xf16>) -> (tensor<5xf16>, tensor<5xf16>, tensor<5xf16>) attributes {hacc.function_kind = #hacc.function_kind<HOST>, hacc.host_func_type = #hacc.host_func_type<host_entry>} {
    %c0 = arith.constant 0.0 : f16
    %t0 = tensor.empty() : tensor<5xf16>
    %fill0 = linalg.fill ins(%c0 : f16) outs(%t0 : tensor<5xf16>) -> tensor<5xf16>
    %r0 = linalg.reduce {arith.addf} ins(%arg0 : tensor<?x5xf16>) outs(%fill0 : tensor<5xf16>) dimensions = [0]
    %t1 = tensor.empty() : tensor<5xf16>
    %fill1 = linalg.fill ins(%c0 : f16) outs(%t1 : tensor<5xf16>) -> tensor<5xf16>
    %r1 = linalg.reduce {arith.addf} ins(%arg1 : tensor<?x5xf16>) outs(%fill1 : tensor<5xf16>) dimensions = [0]
    %r2 = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%r0, %r1 : tensor<5xf16>, tensor<5xf16>) outs(%fill1 : tensor<5xf16>) -> tensor<5xf16>
    func.return %r0, %r1, %r2 : tensor<5xf16>, tensor<5xf16>, tensor<5xf16>
  }
}

// CHECK: module attributes {
// CHECK-SAME: llvm.data_layout = "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128"
// CHECK-SAME: llvm.target_triple = "riscv64-unknown-linux-gnu"
// CHECK: llvm.func @kernel
// CHECK: llvm.func @wrapper
