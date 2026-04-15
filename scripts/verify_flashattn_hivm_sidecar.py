#!/usr/bin/env python3

import argparse
import json
import subprocess
from pathlib import Path


DEFAULT_CPU_RUNNER_PIPELINE = (
    "wrapper-name= "
    "target-triple=riscv64-unknown-linux-gnu "
    "data-layout=e-m:e-p:64:64-i64:64-i128:128-n32:64-S128 "
    "target-cpu=generic-rv64 "
    "target-features=+m,+a,+f,+d,+c,+v,+zfh,+zvl128b "
    "target-abi=lp64d"
)
FORBIDDEN_LOWERED_PATTERNS = ("vector.transfer_", "builtin.unrealized_conversion_cast", "cf.br")


def run_checked(cmd: list[str], cwd: Path) -> None:
    subprocess.run(cmd, cwd=cwd, check=True)


def ensure_forbidden_patterns_absent(path: Path) -> None:
    text = path.read_text()
    offenders = [pattern for pattern in FORBIDDEN_LOWERED_PATTERNS if pattern in text]
    if offenders:
        joined = ", ".join(offenders)
        raise RuntimeError(f"{path} still contains forbidden lowered patterns: {joined}")


def ensure_non_empty(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"{path} was not created or is empty")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Replay an official FlashAttention TTAdapter artifact through HFusion, HIVM, CPU-runner lowering, and LLVM IR emission."
    )
    parser.add_argument(
        "--input-ttadapter",
        required=True,
        help="Path to the official kernel.ttadapter.mlir artifact to replay",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/flashattn-hivm-sidecar-replay",
        help="Directory where replay artifacts will be written",
    )
    parser.add_argument(
        "--build-dir",
        default="build/ascendnpu-ir-pinned",
        help="Pinned AscendNPU-IR build directory that provides bishengir-opt and mlir-translate",
    )
    args = parser.parse_args()

    input_ttadapter = Path(args.input_ttadapter).resolve()
    if not input_ttadapter.is_file():
        raise SystemExit(f"missing TTAdapter artifact: {input_ttadapter}")

    build_dir = (repo_root / args.build_dir).resolve()
    bishengir_opt = build_dir / "bin" / "bishengir-opt"
    mlir_translate = build_dir / "bin" / "mlir-translate"
    for tool in (bishengir_opt, mlir_translate):
        if not tool.is_file():
            raise SystemExit(f"missing required tool: {tool}")

    output_dir = (repo_root / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    lower_hfusion = output_dir / "kernel.lower_hfusion.mlir"
    hivm = output_dir / "kernel.hivm.mlir"
    lowered = output_dir / "kernel.lowered.mlir"
    llvm_ir = output_dir / "kernel.ll"

    run_checked(
        [
            str(bishengir_opt),
            str(input_ttadapter),
            "--lower-hfusion-pipeline=enable-triton-kernel-compile=true",
            "-o",
            str(lower_hfusion),
        ],
        repo_root,
    )
    run_checked(
        [
            str(bishengir_opt),
            str(lower_hfusion),
            "--convert-to-hivm-pipeline=enable-triton-kernel-compile=true",
            "-o",
            str(hivm),
        ],
        repo_root,
    )
    run_checked(
        [
            str(bishengir_opt),
            str(hivm),
            f"--lower-for-cpu-runner-pipeline={DEFAULT_CPU_RUNNER_PIPELINE}",
            "-o",
            str(lowered),
        ],
        repo_root,
    )
    run_checked(
        [
            str(mlir_translate),
            "--allow-unregistered-dialect",
            "--mlir-to-llvmir",
            str(lowered),
            "-o",
            str(llvm_ir),
        ],
        repo_root,
    )

    ensure_forbidden_patterns_absent(lowered)
    ensure_non_empty(llvm_ir)

    summary = {
        "input_ttadapter": str(input_ttadapter),
        "lower_hfusion": str(lower_hfusion),
        "hivm": str(hivm),
        "lowered": str(lowered),
        "llvm_ir": str(llvm_ir),
        "llvm_ir_bytes": llvm_ir.stat().st_size,
        "forbidden_lowered_patterns": list(FORBIDDEN_LOWERED_PATTERNS),
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
