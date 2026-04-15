//===- ExecutionEnginePipelines.cpp - Pipelines for Execution Engine ------===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/Annotation/Transforms/Passes.h"
#include "bishengir/Dialect/Tensor/Transforms/Passes.h"
#include "bishengir/ExecutionEngine/Passes.h"
#include "bishengir/Transforms/Passes.h"
#include "mlir/Conversion/Passes.h"
#include "mlir/Conversion/VectorToSCF/VectorToSCF.h"
#include "mlir/Dialect/Affine/Passes.h"
#include "mlir/Dialect/Arith/Transforms/Passes.h"
#include "mlir/Dialect/Bufferization/Pipelines/Passes.h"
#include "mlir/Dialect/Bufferization/Transforms/OneShotAnalysis.h"
#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/LLVMIR/LLVMAttrs.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"

using namespace mlir;

//===----------------------------------------------------------------------===//
// Pipeline implementation.
//===----------------------------------------------------------------------===//

namespace {

bool isRiscvVectorTarget(const execution_engine::CPURunnerPipelineOptions &options) {
  return StringRef(options.targetTriple).starts_with("riscv64") &&
         options.targetFeatures.find("+v") != std::string::npos;
}

unsigned getRiscvVectorizeWidth(
    const execution_engine::CPURunnerPipelineOptions &options) {
  if (options.riscvVectorizeWidth > 0)
    return options.riscvVectorizeWidth;
  constexpr unsigned kFallbackZvlBits = 128;
  constexpr unsigned kTargetVectorizeBits = 128;
  unsigned zvlBits = kFallbackZvlBits;
  SmallVector<StringRef> features;
  StringRef(options.targetFeatures).split(features, ',', /*MaxSplit=*/-1,
                                          /*KeepEmpty=*/false);
  for (StringRef feature : features) {
    feature = feature.trim();
    if (!feature.consume_front("+zvl") || !feature.consume_back("b"))
      continue;
    unsigned parsedBits = 0;
    if (feature.getAsInteger(10, parsedBits))
      continue;
    zvlBits = parsedBits;
    break;
  }
  // Keep the fixed vector width within one minimum hardware VLEN. The public
  // no-zfh path still scalarizes some half<->float conversions via soft-fp
  // libcalls, and wider fixed vectors force RVV spills across those calls.
  return std::max(1u, zvlBits / kTargetVectorizeBits);
}

class SetLLVMModuleTargetPass
    : public PassWrapper<SetLLVMModuleTargetPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SetLLVMModuleTargetPass)

  SetLLVMModuleTargetPass(StringRef targetTriple, StringRef dataLayout,
                          StringRef targetCPU, StringRef targetFeatures,
                          StringRef targetABI)
      : targetTriple(targetTriple.str()), dataLayout(dataLayout.str()),
        targetCPU(targetCPU.str()), targetFeatures(targetFeatures.str()),
        targetABI(targetABI.str()) {}

  void runOnOperation() override {
    ModuleOp module = getOperation();
    Builder builder(module.getContext());
    if (!targetTriple.empty()) {
      module->setAttr(LLVM::LLVMDialect::getTargetTripleAttrName(),
                      StringAttr::get(module.getContext(), targetTriple));
    }
    if (!dataLayout.empty()) {
      module->setAttr(LLVM::LLVMDialect::getDataLayoutAttrName(),
                      StringAttr::get(module.getContext(), dataLayout));
    }
    module.walk([&](LLVM::LLVMFuncOp funcOp) {
      if (!targetCPU.empty())
        funcOp.setTargetCpu(targetCPU);
      if (!targetFeatures.empty())
        funcOp.setTargetFeaturesAttr(
            LLVM::TargetFeaturesAttr::get(module.getContext(), targetFeatures));
      if (!targetABI.empty()) {
        SmallVector<Attribute> passthroughAttrs;
        if (auto passthrough = funcOp.getPassthroughAttr()) {
          for (Attribute attr : passthrough) {
            auto arrayAttr = dyn_cast<ArrayAttr>(attr);
            if (!arrayAttr || arrayAttr.size() != 2) {
              passthroughAttrs.push_back(attr);
              continue;
            }
            auto keyAttr = dyn_cast<StringAttr>(arrayAttr[0]);
            if (keyAttr && keyAttr.getValue() == "target-abi")
              continue;
            passthroughAttrs.push_back(attr);
          }
        }
        passthroughAttrs.push_back(ArrayAttr::get(
            module.getContext(),
            {builder.getStringAttr("target-abi"),
             builder.getStringAttr(targetABI)}));
        funcOp.setPassthroughAttr(
            ArrayAttr::get(module.getContext(), passthroughAttrs));
      }
    });
  }

private:
  std::string targetTriple;
  std::string dataLayout;
  std::string targetCPU;
  std::string targetFeatures;
  std::string targetABI;
};

} // namespace

void execution_engine::buildCPURunnerPipeline(
    OpPassManager &pm, const CPURunnerPipelineOptions &options) {
  // Preprocessing Passes
  if (!options.wrapperName.empty()) {
    ExecutionEngineHostMainCreatorOptions hostFuncWrapperOpts;
    hostFuncWrapperOpts.wrapperName = options.wrapperName;
    pm.addPass(execution_engine::createCreateHostMainPass(hostFuncWrapperOpts));
  }

  // Conversion to upstream dialect Passes
  pm.addPass(createConvertHIVMToUpstreamPass());

  // Decompose tensor.concat into slices before bufferization
  pm.addNestedPass<func::FuncOp>(tensor::createDecomposeTensorConcatPass());
  pm.addPass(bufferization::createEmptyTensorToAllocTensorPass());

  // Bufferization Passes
  bufferization::OneShotBufferizationOptions bufferizationOpts;
  bufferizationOpts.bufferizeFunctionBoundaries = true;
  bufferizationOpts.setFunctionBoundaryTypeConversion(
      bufferization::LayoutMapOption::IdentityLayoutMap);
  bufferizationOpts.allowReturnAllocsFromLoops = true;
  pm.addPass(bufferization::createOneShotBufferizePass(bufferizationOpts));

  bufferization::buildBufferDeallocationPipeline(
      pm, bufferization::BufferDeallocationPipelineOptions());

  // Lower to LLVM Passes
  pm.addPass(createBufferizationToMemRefPass());
  pm.addNestedPass<func::FuncOp>(
      bufferization::createFinalizingBufferizePass());
  pm.addPass(annotation::createAnnotationLoweringPass());
  pm.addPass(memref::createExpandStridedMetadataPass());
  if (isRiscvVectorTarget(options)) {
    pm.addPass(createConvertLinalgToAffineLoopsPass());
    affine::AffineVectorizeOptions vectorizeOptions;
    vectorizeOptions.vectorSizes = {getRiscvVectorizeWidth(options)};
    pm.addNestedPass<func::FuncOp>(affine::createAffineVectorize(vectorizeOptions));
    // RISCV vector lowering leaves transfer ops behind unless they are
    // scalarized before the SCF/LLVM tail.
    VectorTransferToSCFOptions vectorToSCFOptions;
    vectorToSCFOptions.setTargetRank(0);
    pm.addPass(createConvertVectorToSCFPass(vectorToSCFOptions));
  } else {
    pm.addPass(createConvertLinalgToLoopsPass());
  }
  CanonicalizerOptions canonicalizerOpts;
  SmallVector<std::string> disabledPatterns(
      {"ReinterpretCastConstantArgumentFolder"});
  canonicalizerOpts.disabledPatterns = disabledPatterns;
  pm.addPass(bishengir::createExtendedCanonicalizerPass(canonicalizerOpts));
  pm.addPass(createLowerAffinePass());
  pm.addPass(createConvertSCFToCFPass());
  pm.addPass(arith::createArithExpandOpsPass());
  pm.addPass(createConvertVectorToLLVMPass());
  pm.addPass(createConvertMathToLLVMPass());
  pm.addPass(createConvertMathToLibmPass());
  pm.addPass(createFinalizeMemRefToLLVMConversionPass());
  pm.addPass(createConvertFuncToLLVMPass());
  pm.addPass(createConvertControlFlowToLLVMPass());
  pm.addPass(createConvertIndexToLLVMPass());
  pm.addPass(createArithToLLVMConversionPass());
  pm.addPass(createReconcileUnrealizedCastsPass());
  if (!options.targetTriple.empty() || !options.dataLayout.empty() ||
      !options.targetCPU.empty() || !options.targetFeatures.empty() ||
      !options.targetABI.empty()) {
    pm.addPass(std::make_unique<SetLLVMModuleTargetPass>(
        options.targetTriple, options.dataLayout, options.targetCPU,
        options.targetFeatures, options.targetABI));
  }
}

//===----------------------------------------------------------------------===//
// Pipeline registration.
//===----------------------------------------------------------------------===//

void execution_engine::registerAllPipelines() {
  PassPipelineRegistration<CPURunnerPipelineOptions>(
      "lower-for-cpu-runner-pipeline",
      "Lower MLIR to LLVM MLIR to prepare it for CPU runner.",
      buildCPURunnerPipeline);
}
