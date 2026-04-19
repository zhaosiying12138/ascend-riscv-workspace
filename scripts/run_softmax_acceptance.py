#!/usr/bin/env python3

import argparse
import json
import math
import os
from pathlib import Path

import torch
import triton
import triton.language as tl


@triton.jit
def softmax_kernel(
    output_ptr,
    input_ptr,
    input_row_stride,
    output_row_stride,
    n_rows,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    row_start_ptr = input_ptr + row_idx * input_row_stride
    row_offsets = tl.arange(0, 1)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    block_offsets = row_offsets[:, None] * BLOCK_SIZE + col_offsets[None, :]
    input_ptrs = row_start_ptr + block_offsets
    mask = block_offsets < n_cols
    row = tl.load(input_ptrs, mask=mask, other=-float("inf"))
    row_minus_max = row - tl.max(row, axis=1)
    numerator = tl.exp(row_minus_max)
    denominator = tl.sum(numerator, axis=1)
    output = numerator / denominator
    output_row_start_ptr = output_ptr + row_idx * output_row_stride
    output_ptrs = output_row_start_ptr + block_offsets
    tl.store(output_ptrs, output, mask=mask)


def _json_safe(value):
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        if math.isnan(value):
            return "NaN"
        return "Infinity" if value > 0 else "-Infinity"
    if isinstance(value, dict):
        return {key: _json_safe(nested) for key, nested in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value


def write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(payload), indent=2, allow_nan=False))


def set_env_if_present(var_name: str, value: str):
    if value:
        os.environ[var_name] = value
    else:
        os.environ.pop(var_name, None)


def is_power_of_two(value: int):
    return value > 0 and (value & (value - 1)) == 0


def get_tensor_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def print_tensor_comparison(reference: torch.Tensor, output: torch.Tensor):
    print(reference)
    print(output)
    print(
        "The maximum difference between torch and triton is "
        f"{torch.max(torch.abs(reference - output))}"
    )


def run_case(case_dir: Path, rows: int, cols: int, block_size: int, print_results: bool):
    dtype = torch.float32
    device = get_tensor_device()
    x = torch.randn((rows, cols), device=device, dtype=dtype)
    output = torch.empty_like(x)
    softmax_kernel[(rows,)](
        output,
        x,
        x.stride(0),
        output.stride(0),
        rows,
        cols,
        BLOCK_SIZE=block_size,
        emit_artifacts_dir=str(case_dir),
    )
    host_output = output.detach().cpu()
    reference = torch.softmax(x.detach().cpu(), dim=1)
    if print_results:
        print_tensor_comparison(reference, host_output)
    abs_err = (host_output - reference).abs()
    denom = torch.maximum(reference.abs(), torch.full_like(reference, 1e-6))
    rel_err = abs_err / denom
    result = {
        "rows": rows,
        "cols": cols,
        "dtype": str(dtype),
        "block_size": block_size,
        "artifact_dir": str(case_dir),
        "max_abs_err": float(abs_err.max().item()),
        "max_rel_err": float(rel_err.max().item()),
        "pass": bool(torch.allclose(host_output, reference, atol=1e-6, rtol=1e-6)),
        "completed": True,
    }
    write_json(case_dir / "validation.json", result)
    return result


def build_case_error(case_dir: Path, rows: int, cols: int, block_size: int, error: Exception):
    result = {
        "rows": rows,
        "cols": cols,
        "dtype": str(torch.float32),
        "block_size": block_size,
        "artifact_dir": str(case_dir),
        "max_abs_err": None,
        "max_rel_err": None,
        "pass": False,
        "completed": False,
        "error": f"{type(error).__name__}: {error}",
    }
    write_json(case_dir / "validation.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description="Run a minimal Triton softmax through the public riscv64-qemu backend.")
    parser.add_argument("--artifact-dir", default="artifacts/softmax", help="Output root for validation artifacts")
    parser.add_argument("--rows", type=int, default=32, help="Number of rows")
    parser.add_argument("--cols", type=int, default=128, help="Number of columns")
    parser.add_argument("--block-size", type=int, default=128, help="Elements processed per row")
    parser.add_argument("--qemu-executable", default="", help="Optional qemu-riscv64 override")
    parser.add_argument("--qemu-cpu", default="", help="Optional QEMU CPU model/property string")
    parser.add_argument("--qemu-sysroot", default="", help="Optional QEMU sysroot override")
    parser.add_argument("--guest-trace", action="store_true", help="Enable guest trace logging")
    parser.add_argument("--print-results", action="store_true", help="Print torch/triton outputs and max diff")
    args = parser.parse_args()

    if args.block_size < args.cols:
        raise SystemExit("--block-size must be at least --cols")
    if not is_power_of_two(args.block_size):
        raise SystemExit("--block-size must be a positive power of two")

    os.environ["TRITON_ACTIVE_BACKEND"] = "ascend"
    os.environ["TRITON_CPU_BACKEND_ARCH"] = "riscv64-qemu"
    set_env_if_present("TRITON_QEMU_EXECUTABLE", args.qemu_executable)
    set_env_if_present("TRITON_QEMU_CPU", args.qemu_cpu)
    set_env_if_present("TRITON_QEMU_SYSROOT", args.qemu_sysroot)
    if args.guest_trace:
        os.environ["TRITON_QEMU_GUEST_TRACE"] = "1"
    else:
        os.environ.pop("TRITON_QEMU_GUEST_TRACE", None)

    artifact_root = Path(args.artifact_dir)
    case_dir = artifact_root / "case0"
    try:
        result = run_case(case_dir, args.rows, args.cols, args.block_size, args.print_results)
    except Exception as error:
        result = build_case_error(case_dir, args.rows, args.cols, args.block_size, error)

    summary = {
        "completed_cases": 1 if result.get("completed") else 0,
        "expected_cases": 1,
        "completed": bool(result.get("completed")),
        "pass": bool(result.get("pass")),
        "results": [result],
    }
    write_json(artifact_root / "summary.json", summary)
    if not summary["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
