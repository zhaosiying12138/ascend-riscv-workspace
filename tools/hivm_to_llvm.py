#!/usr/bin/env python3

import argparse
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Lower HIVM MLIR to LLVM dialect MLIR and LLVM IR.")
    parser.add_argument("--input", required=True, help="Path to input hivm.mlir")
    parser.add_argument("--output-llvm-mlir", required=True, help="Path to output LLVM dialect MLIR")
    parser.add_argument("--output-llvm-ir", required=True, help="Path to output LLVM IR")
    parser.add_argument("--target-triple", default="", help="LLVM target triple")
    parser.add_argument("--data-layout", default="", help="LLVM data layout")
    parser.add_argument("--bishengir-opt", default="bishengir-opt", help="Path to bishengir-opt")
    parser.add_argument("--mlir-translate", default="mlir-translate", help="Path to mlir-translate")
    parser.add_argument("--wrapper-name", default="main", help="CPU runner wrapper name")
    args = parser.parse_args()

    llvm_mlir_path = Path(args.output_llvm_mlir)
    llvm_ir_path = Path(args.output_llvm_ir)
    llvm_mlir_path.parent.mkdir(parents=True, exist_ok=True)
    llvm_ir_path.parent.mkdir(parents=True, exist_ok=True)

    pipeline = [f"wrapper-name={args.wrapper_name}"]
    if args.target_triple:
        pipeline.append(f"target-triple={args.target_triple}")
    if args.data_layout:
        pipeline.append(f"data-layout={args.data_layout}")
    pipeline_arg = " ".join(pipeline)

    subprocess.check_call(
        [
            args.bishengir_opt,
            args.input,
            f"--lower-for-cpu-runner-pipeline={pipeline_arg}",
            "-o",
            str(llvm_mlir_path),
        ]
    )
    subprocess.check_call(
        [
            args.mlir_translate,
            str(llvm_mlir_path),
            "--mlir-to-llvmir",
            "-o",
            str(llvm_ir_path),
        ]
    )


if __name__ == "__main__":
    main()
