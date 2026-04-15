// REQUIRES: execution-engine
// RUN: bishengir-opt --execution-engine-convert-hivm-to-upstream %s | FileCheck %s --check-prefix=CHECK-CONVERT
// RUN: bishengir-opt --lower-for-cpu-runner-pipeline='wrapper-name= target-triple=riscv64-unknown-linux-gnu data-layout=e-m:e-p:64:64-i64:64-i128:128-n32:64-S128 target-cpu=generic-rv64 target-features=+m,+a,+f,+d,+c,+v,+zfh,+zvl128b target-abi=lp64d' %s | FileCheck %s --check-prefix=CHECK-LOWER
// RUN: bishengir-opt --lower-for-cpu-runner-pipeline='wrapper-name= target-triple=riscv64-unknown-linux-gnu data-layout=e-m:e-p:64:64-i64:64-i128:128-n32:64-S128 target-cpu=generic-rv64 target-features=+m,+a,+f,+d,+c,+v,+zfh,+zvl128b target-abi=lp64d' %s | mlir-translate --allow-unregistered-dialect --mlir-to-llvmir | FileCheck %s --check-prefix=CHECK-LLVM

func.func @triton_kernel_slice(%arg0: memref<?xf16>, %arg1: memref<?xf16>, %arg2: memref<?xf16>, %grid_x: i32, %grid_y: i32, %grid_z: i32) attributes {hacc.function_kind = #hacc.function_kind<HOST>, hacc.host_func_type = #hacc.host_func_type<host_entry>} {
  %true = arith.constant true
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %logical_xy = arith.muli %grid_x, %grid_y : i32
  %logical_xyz = arith.muli %logical_xy, %grid_z : i32
  annotation.mark %logical_xyz {logical_block_num} : i32
  %block = hivm.hir.get_block_idx -> i64
  %block_i32 = arith.trunci %block : i64 to i32
  %block_idx = arith.index_cast %block_i32 : i32 to index
  %base = arith.muli %block_idx, %c4 : index
  %lhs = memref.reinterpret_cast %arg0 to offset: [%base], sizes: [4, 4], strides: [4, 1] : memref<?xf16> to memref<4x4xf16, strided<[4, 1], offset: ?>>
  %rhs = memref.reinterpret_cast %arg1 to offset: [%base], sizes: [4, 4], strides: [4, 1] : memref<?xf16> to memref<4x4xf16, strided<[4, 1], offset: ?>>
  %out = memref.reinterpret_cast %arg2 to offset: [%base], sizes: [4, 4], strides: [4, 1] : memref<?xf16> to memref<4x4xf16, strided<[4, 1], offset: ?>>

  %lhs_alloc = memref.alloc() : memref<4x4xf16>
  hivm.hir.load ins(%lhs : memref<4x4xf16, strided<[4, 1], offset: ?>>) outs(%lhs_alloc : memref<4x4xf16>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
  %lhs_tensor = bufferization.to_tensor %lhs_alloc restrict writable : memref<4x4xf16>

  %rhs_alloc = memref.alloc() : memref<4x4xf16>
  hivm.hir.load ins(%rhs : memref<4x4xf16, strided<[4, 1], offset: ?>>) outs(%rhs_alloc : memref<4x4xf16>) init_out_buffer = false may_implicit_transpose_with_last_axis = false
  %rhs_tensor = bufferization.to_tensor %rhs_alloc restrict writable : memref<4x4xf16>

  %acc_init = tensor.empty() : tensor<4x4xf32>
  %mmad = hivm.hir.mmadL1 {b_transpose} ins(%lhs_tensor, %rhs_tensor, %true, %c0, %c0, %c0 : tensor<4x4xf16>, tensor<4x4xf16>, i1, index, index, index) outs(%acc_init : tensor<4x4xf32>) -> tensor<4x4xf32>

  %mask_init = tensor.empty() : tensor<4x4xi1>
  %mask = hivm.hir.vcmp ins(%mmad, %mmad : tensor<4x4xf32>, tensor<4x4xf32>) outs(%mask_init : tensor<4x4xi1>) compare_mode = <eq> -> tensor<4x4xi1>

  %cast_init = tensor.empty() : tensor<4x4xf16>
  %cast = hivm.hir.vcast ins(%mmad : tensor<4x4xf32>) outs(%cast_init : tensor<4x4xf16>) -> tensor<4x4xf16>
  %select_init = tensor.empty() : tensor<4x4xf16>
  %selected = hivm.hir.vsel ins(%mask, %cast, %cast : tensor<4x4xi1>, tensor<4x4xf16>, tensor<4x4xf16>) outs(%select_init : tensor<4x4xf16>) -> tensor<4x4xf16>
  hivm.hir.store ins(%selected : tensor<4x4xf16>) outs(%out : memref<4x4xf16, strided<[4, 1], offset: ?>>)
  func.return
}

// CHECK-CONVERT-LABEL: func.func @triton_kernel_slice
// CHECK-CONVERT: scf.for
// CHECK-CONVERT: bufferization.to_tensor %[[LHS:[^ ]+]] restrict : memref<4x4xf16, strided<[4, 1], offset: ?>>
// CHECK-CONVERT: bufferization.materialize_in_destination
// CHECK-CONVERT: linalg.matmul_transpose_b
// CHECK-CONVERT: linalg.map { arith.cmpf
// CHECK-CONVERT: linalg.map { arith.truncf
// CHECK-CONVERT-NOT: hivm.hir.get_block_idx
// CHECK-CONVERT-NOT: hivm.hir.mmadL1
// CHECK-CONVERT-NOT: hivm.hir.vcmp
// CHECK-CONVERT-NOT: hivm.hir.vcast

// CHECK-LOWER: module attributes {
// CHECK-LOWER-SAME: llvm.data_layout = "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128"
// CHECK-LOWER-SAME: llvm.target_triple = "riscv64-unknown-linux-gnu"
// CHECK-LOWER: llvm.func @triton_kernel_slice
// CHECK-LOWER-SAME: target_cpu = "generic-rv64"
// CHECK-LOWER-SAME: target_features = #llvm.target_features<["+m", "+a", "+f", "+d", "+c", "+v", "+zfh", "+zvl128b"]>

// CHECK-LLVM: target datalayout = "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128"
// CHECK-LLVM: target triple = "riscv64-unknown-linux-gnu"
// CHECK-LLVM: define void @triton_kernel_slice(
// CHECK-LLVM: attributes #1 = { "target-abi"="lp64d" "target-cpu"="generic-rv64" "target-features"="+m,+a,+f,+d,+c,+v,+zfh,+zvl128b" }
