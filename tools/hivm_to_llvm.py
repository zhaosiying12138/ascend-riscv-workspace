#!/usr/bin/env python3

import argparse
import math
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


def _parse_riscv_target_features(target_features: str) -> dict[str, bool]:
    enabled_features: dict[str, bool] = {}
    for raw_feature in target_features.split(","):
        feature = raw_feature.strip()
        if not feature:
            continue
        sign = "+"
        if feature[0] in "+-":
            sign = feature[0]
            feature = feature[1:]
        if not feature:
            continue
        enabled_features[feature] = sign != "-"
    return enabled_features


def _parse_riscv_zvl_bits(target_features: str) -> int:
    features = _parse_riscv_target_features(target_features)
    for feature, enabled in features.items():
        if not enabled:
            continue
        match = re.fullmatch(r"zvl(\d+)b", feature)
        if match:
            return int(match.group(1))
    return 128


def _infer_riscv_tensor_element_bits(hivm_text: str) -> int:
    candidates: list[int] = []
    for element_type in re.findall(r"tensor<[^>\n]*x([A-Za-z0-9]+)>", hivm_text):
        if element_type in {"f16", "bf16", "i16", "ui16"}:
            candidates.append(16)
        elif element_type in {"f32", "i32", "ui32"}:
            candidates.append(32)
        elif element_type in {"f64", "i64", "ui64"}:
            candidates.append(64)
        elif element_type in {"i8", "ui8"}:
            candidates.append(8)
    return min(candidates, default=32)


def _round_down_to_power_of_two(value: int) -> int:
    if value <= 1:
        return 1
    return 1 << int(math.floor(math.log2(value)))


def _infer_riscv_vectorize_width(hivm_text: str, target_features: str) -> int:
    features = _parse_riscv_target_features(target_features)
    if not features.get("v", False):
        return 1

    element_bits = _infer_riscv_tensor_element_bits(hivm_text)
    if element_bits == 16 and not (
        features.get("zfh", False) and features.get("zvfh", False)
    ):
        # The no-zvfh path still scalarizes half arithmetic via soft-fp libcalls.
        return 1

    zvl_bits = _parse_riscv_zvl_bits(target_features)
    lane_width = max(1, zvl_bits // max(8, element_bits))
    # Keep the fixed vector within one minimum hardware VLEN (LMUL=1).
    return _round_down_to_power_of_two(lane_width)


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
    hivm_text = Path(args.input).read_text()

    pipeline = [f"wrapper-name={args.wrapper_name}"]
    if args.target_triple:
        pipeline.append(f"target-triple={args.target_triple}")
    if args.data_layout:
        pipeline.append(f"data-layout={args.data_layout}")
    if args.target_cpu:
        pipeline.append(f"target-cpu={args.target_cpu}")
    if args.target_features:
        pipeline.append(f"target-features={args.target_features}")
    riscv_vectorize_width = args.riscv_vectorize_width
    if riscv_vectorize_width <= 0:
        riscv_vectorize_width = _infer_riscv_vectorize_width(
            hivm_text, args.target_features
        )
    if riscv_vectorize_width > 0:
        pipeline.append(f"riscv-vectorize-width={riscv_vectorize_width}")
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
            "--allow-unregistered-dialect",
            str(llvm_mlir_path),
            "--mlir-to-llvmir",
            "-o",
            str(llvm_ir_path),
        ]
    )


if __name__ == "__main__":
    main()
