// REQUIRES: execution-engine
// RUN: bishengir-opt --mlir-disable-threading --lower-for-cpu-runner-pipeline='wrapper-name= target-triple=riscv64-unknown-linux-gnu data-layout=e-m:e-p:64:64-i64:64-i128:128-n32:64-S128 target-cpu=generic-rv64 target-features=+m,+a,+f,+d,+c,+v,+zvl512b target-abi=lp64d riscv-vectorize-width=4' --mlir-print-ir-after=convert-linalg-to-affine-loops %s 2>&1 | FileCheck %s --check-prefix=CHECK-AFFINE
// RUN: bishengir-opt --lower-for-cpu-runner-pipeline='wrapper-name= target-triple=riscv64-unknown-linux-gnu data-layout=e-m:e-p:64:64-i64:64-i128:128-n32:64-S128 target-cpu=generic-rv64 target-features=+m,+a,+f,+d,+c,+v,+zvl512b target-abi=lp64d riscv-vectorize-width=4' %s | mlir-translate --allow-unregistered-dialect --mlir-to-llvmir | FileCheck %s --check-prefix=CHECK-LLVM

module {
  func.func @kernel(%src: memref<128x128xf32>, %dst_max: memref<128x1xf32>, %dst_sum: memref<128x1xf32>) attributes {hacc.function_kind = #hacc.function_kind<HOST>, hacc.host_func_type = #hacc.host_func_type<host_entry>} {
    hivm.hir.vreduce <max> ins(%src : memref<128x128xf32>) outs(%dst_max : memref<128x1xf32>) reduce_dims = [1]
    hivm.hir.vreduce <sum> ins(%src : memref<128x128xf32>) outs(%dst_sum : memref<128x1xf32>) reduce_dims = [1]
    func.return
  }
}

// CHECK-AFFINE: IR Dump After ConvertLinalgToAffineLoopsPass (convert-linalg-to-affine-loops)
// CHECK-AFFINE-LABEL: func.func @kernel
// CHECK-AFFINE: scf.for
// CHECK-AFFINE: vector.transfer_read {{.*}} : memref<128x128xf32>, vector<4xf32>
// CHECK-AFFINE: vector.reduction <maxnumf>, {{.*}} : vector<4xf32> into f32
// CHECK-AFFINE: vector.reduction <add>, {{.*}} : vector<4xf32> into f32
// CHECK-AFFINE-NOT: affine.for

// CHECK-LLVM: @llvm.vector.reduce.fmax.v4f32
// CHECK-LLVM: @llvm.vector.reduce.fadd.v4f32
// CHECK-LLVM-NOT: extractelement <4 x
// CHECK-LLVM-NOT: insertvalue [4 x <1 x
// CHECK-LLVM-NOT: store [4 x <1 x
