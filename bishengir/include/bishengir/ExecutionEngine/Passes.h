//===- Passes.h - Execution Engine pass entrypoints -------------*- C++ -*-===//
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
//
// This header file defines prototypes that expose pass constructors.
//
//===----------------------------------------------------------------------===//
#ifndef BISHENGIR_EXECUTION_ENGINE_TRANSFORMS_PASSES_H
#define BISHENGIR_EXECUTION_ENGINE_TRANSFORMS_PASSES_H

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Pass/Pass.h"

namespace mlir {

#define GEN_PASS_DECL
#include "bishengir/ExecutionEngine/Passes.h.inc"

namespace execution_engine {

/// Create a pass to create wrappers for the only host related functions.
std::unique_ptr<Pass> createCreateHostMainPass(
    const ExecutionEngineHostMainCreatorOptions &options = {});

/// Create a pass to convert HIVM operations to upstream dialect's equivalent.
std::unique_ptr<Pass> createConvertHIVMToUpstreamPass();

struct CPURunnerPipelineOptions
    : public PassPipelineOptions<CPURunnerPipelineOptions> {
  CPURunnerPipelineOptions() = default;

  CPURunnerPipelineOptions(const CPURunnerPipelineOptions &other)
      : CPURunnerPipelineOptions() {
    *this = other;
  }

  CPURunnerPipelineOptions &operator=(const CPURunnerPipelineOptions &other) {
    if (this != &other) {
      this->copyOptionValuesFrom(other);
    }
    return *this;
  }

  PassOptions::Option<std::string> wrapperName{
      *this, "wrapper-name",
      ::llvm::cl::desc("Name of the wrapper function to be generated for the "
                       "single host entry function provided."),
      ::llvm::cl::init("main")};

  PassOptions::Option<std::string> targetTriple{
      *this, "target-triple",
      ::llvm::cl::desc("LLVM target triple attached to the final module."),
      ::llvm::cl::init("")};

  PassOptions::Option<std::string> dataLayout{
      *this, "data-layout",
      ::llvm::cl::desc("LLVM data layout attached to the final module."),
      ::llvm::cl::init("")};

  PassOptions::Option<std::string> targetCPU{
      *this, "target-cpu",
      ::llvm::cl::desc("Target CPU attached to the final LLVM module."),
      ::llvm::cl::init("")};

  PassOptions::Option<std::string> targetFeatures{
      *this, "target-features",
      ::llvm::cl::desc("Target feature string attached to the final LLVM module."),
      ::llvm::cl::init("")};

  PassOptions::Option<unsigned> riscvVectorizeWidth{
      *this, "riscv-vectorize-width",
      ::llvm::cl::desc(
          "Optional fixed affine vector width override for the RISCV CPU runner pipeline."),
      ::llvm::cl::init(0)};

  PassOptions::Option<std::string> targetABI{
      *this, "target-abi",
      ::llvm::cl::desc("Target ABI attached to the final LLVM module."),
      ::llvm::cl::init("")};
};

/// Create a pipeline to lower everything to be compatible with the CPU runner.
void buildCPURunnerPipeline(OpPassManager &pm,
                            const CPURunnerPipelineOptions &options = {});

//===----------------------------------------------------------------------===//
// Registration
//===----------------------------------------------------------------------===//

/// Generate the code for registering passes.
#define GEN_PASS_REGISTRATION
#include "bishengir/ExecutionEngine/Passes.h.inc"

/// Register all Execution-Engine related pipelines.
void registerAllPipelines();

} // namespace execution_engine
} // namespace mlir

#endif // BISHENGIR_EXECUTION_ENGINE_TRANSFORMS_PASSES_H
