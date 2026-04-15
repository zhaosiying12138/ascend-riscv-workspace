#!/usr/bin/env python3

import argparse
import re
import subprocess
from pathlib import Path


def strip_hacc_attrs(llvm_mlir: str) -> str:
    # mlir-translate rejects leftover host-only attrs emitted by the HIVM path.
    llvm_mlir = re.sub(r',\s*hacc\.[A-Za-z0-9_]+\s*=\s*#[^,}\n]+', '', llvm_mlir)
    llvm_mlir = re.sub(r'hacc\.[A-Za-z0-9_]+\s*=\s*#[^,}\n]+,\s*', '', llvm_mlir)
    llvm_mlir = re.sub(r'\{\s*,', '{', llvm_mlir)
    llvm_mlir = re.sub(r',\s*}', '}', llvm_mlir)
    return llvm_mlir


def main():
    parser = argparse.ArgumentParser(description="Lower HIVM MLIR to LLVM dialect MLIR and LLVM IR.")
    parser.add_argument("--input", required=True, help="Path to input hivm.mlir")
    parser.add_argument("--output-llvm-mlir", required=True, help="Path to output LLVM dialect MLIR")
    parser.add_argument("--output-llvm-ir", required=True, help="Path to output LLVM IR")
    parser.add_argument("--target-triple", default="", help="LLVM target triple")
    parser.add_argument("--data-layout", default="", help="LLVM data layout")
    parser.add_argument("--target-cpu", default="", help="Target CPU metadata for downstream codegen")
    parser.add_argument("--target-features", default="", help="Target feature string metadata for downstream codegen")
    parser.add_argument(
        "--riscv-vectorize-width",
        type=int,
        default=0,
        help="Optional fixed affine vector width override for the RISCV CPU runner pipeline",
    )
    parser.add_argument("--target-abi", default="", help="Target ABI metadata for downstream codegen")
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
    if args.target_cpu:
        pipeline.append(f"target-cpu={args.target_cpu}")
    if args.target_features:
        pipeline.append(f"target-features={args.target_features}")
    if args.riscv_vectorize_width > 0:
        pipeline.append(f"riscv-vectorize-width={args.riscv_vectorize_width}")
    if args.target_abi:
        pipeline.append(f"target-abi={args.target_abi}")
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
    llvm_mlir_path.write_text(strip_hacc_attrs(llvm_mlir_path.read_text()))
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
