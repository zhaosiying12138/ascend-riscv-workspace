// REQUIRES: execution-engine
// RUN: bishengir-opt --lower-for-cpu-runner-pipeline=wrapper-name=wrapper %s | FileCheck %s
// RUN: bishengir-opt --lower-for-cpu-runner-pipeline='wrapper-name=wrapper target-triple=riscv64-unknown-linux-gnu data-layout=e-m:e-p:64:64-i64:64-i128:128-n32:64-S128 target-cpu=generic-rv64 target-features=+m,+a,+f,+d,+c,+v,+zfh,+zvl128b target-abi=lp64d' %s | mlir-translate --mlir-to-llvmir | FileCheck %s --check-prefix=CHECK-RISCV-LLVMIR
// RUN: bishengir-opt --mlir-disable-threading --lower-for-cpu-runner-pipeline='wrapper-name=wrapper target-triple=riscv64-unknown-linux-gnu data-layout=e-m:e-p:64:64-i64:64-i128:128-n32:64-S128 target-cpu=generic-rv64 target-features=+m,+a,+f,+d,+c,+v,+zvl512b target-abi=lp64d riscv-vectorize-width=4' --mlir-print-ir-after=convert-vector-to-scf %s 2>&1 | FileCheck %s --check-prefix=CHECK-RISCV-VEC-SCF
// RUN: bishengir-opt --lower-for-cpu-runner-pipeline='wrapper-name=wrapper target-triple=riscv64-unknown-linux-gnu data-layout=e-m:e-p:64:64-i64:64-i128:128-n32:64-S128 target-cpu=generic-rv64 target-features=+m,+a,+f,+d,+c,+v,+zvl512b target-abi=lp64d riscv-vectorize-width=4' %s | mlir-translate --allow-unregistered-dialect --mlir-to-llvmir | FileCheck %s --check-prefix=CHECK-RISCV-VEC-LLVMIR

module {
    func.func @kernel(%arg0: tensor<?x5xf16>, %arg1: tensor<?x5xf16>) -> (tensor<5xf16>, tensor<5xf16>, tensor<5xf16>) attributes {hacc.function_kind = #hacc.function_kind<HOST>, hacc.host_func_type = #hacc.host_func_type<host_entry>} {
        %c0 = arith.constant 0.: f16
        %00 = tensor.empty() : tensor<5xf16>
        %000 = linalg.fill ins(%c0: f16) outs(%00: tensor<5xf16>) -> tensor<5xf16>
        %1 = linalg.reduce {arith.addf} ins(%arg0: tensor<?x5xf16>) outs(%000: tensor<5xf16>) dimensions = [0]
        %01 = tensor.empty() : tensor<5xf16>
        %001 = linalg.fill ins(%c0: f16) outs(%01: tensor<5xf16>) -> tensor<5xf16>
        %2 = linalg.reduce {arith.addf} ins(%arg1: tensor<?x5xf16>) outs(%001: tensor<5xf16>) dimensions = [0]
        %3 = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%1, %2: tensor<5xf16>, tensor<5xf16>) outs(%001: tensor<5xf16>) -> tensor<5xf16>
        func.return %1, %2, %3 :tensor<5xf16>, tensor<5xf16>, tensor<5xf16>
    }
}

// CHECK-LABEL:   llvm.func @kernel

// CHECK-LABEL:   llvm.func @wrapper

// CHECK-RISCV-LLVMIR: target triple = "riscv64-unknown-linux-gnu"
// CHECK-RISCV-LLVMIR: attributes #[[ATTR:[0-9]+]] = { {{.*}}"target-abi"="lp64d"{{.*}}"target-cpu"="generic-rv64"{{.*}}"target-features"="+m,+a,+f,+d,+c,+v,+zfh,+zvl128b"{{.*}} }
// CHECK-RISCV-LLVMIR: define{{.*}}@kernel{{.*}} #[[ATTR]]

// CHECK-RISCV-VEC-SCF: IR Dump After ConvertVectorToSCF (convert-vector-to-scf)
// CHECK-RISCV-VEC-SCF: arith.addf {{.*}} : vector<4xf16>
// CHECK-RISCV-VEC-SCF: vector.transfer_write {{.*}} : vector<4xf16>, memref<5xf16>
// CHECK-RISCV-VEC-SCF-NOT: vector.type_cast
// CHECK-RISCV-VEC-SCF-NOT: memref<4xvector<f16>>
// CHECK-RISCV-VEC-SCF: func.func @wrapper

// CHECK-RISCV-VEC-LLVMIR: @llvm.masked.load.v4f16
// CHECK-RISCV-VEC-LLVMIR: fadd <4 x half>
// CHECK-RISCV-VEC-LLVMIR: @llvm.masked.store.v4f16
// CHECK-RISCV-VEC-LLVMIR-NOT: extractelement <4 x
// CHECK-RISCV-VEC-LLVMIR-NOT: insertvalue [4 x <1 x
// CHECK-RISCV-VEC-LLVMIR-NOT: store [4 x <1 x
