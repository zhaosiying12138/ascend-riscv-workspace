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
def matmul_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_bk,
    stride_cm,
    BLOCK_SIZE_K: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    pid_m = pid // N
    pid_n = pid % N

    row_offsets = tl.arange(0, 1)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    k_offsets = row_offsets[:, None] * BLOCK_SIZE_K + offs_k[None, :]
    a = tl.load(
        a_ptr + pid_m * stride_am + k_offsets,
        mask=(pid_m < M) & (k_offsets < K),
        other=0.0,
    )
    b = tl.load(
        b_ptr + k_offsets * stride_bk + pid_n,
        mask=(pid_n < N) & (k_offsets < K),
        other=0.0,
    )
    c = tl.sum(a * b, axis=1)
    tl.store(
        c_ptr + pid_m * stride_cm + pid_n + row_offsets,
        c,
        mask=(pid_m < M) & (pid_n < N) & (row_offsets == 0),
    )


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


def run_case(
    case_dir: Path,
    m: int,
    n: int,
    k: int,
    block_size_m: int,
    block_size_n: int,
    block_size_k: int,
    print_results: bool,
):
    dtype = torch.float32
    device = get_tensor_device()
    a = torch.randn((m, k), device=device, dtype=dtype)
    b = torch.randn((k, n), device=device, dtype=dtype)
    c = torch.empty((m, n), device=device, dtype=dtype)
    grid = (m * n,)
    matmul_kernel[grid](
        a,
        b,
        c,
        m,
        n,
        k,
        a.stride(0),
        b.stride(0),
        c.stride(0),
        BLOCK_SIZE_K=block_size_k,
        emit_artifacts_dir=str(case_dir),
    )
    host_output = c.detach().cpu()
    reference = torch.matmul(a.detach().cpu(), b.detach().cpu())
    if print_results:
        print_tensor_comparison(reference, host_output)
    abs_err = (host_output - reference).abs()
    denom = torch.maximum(reference.abs(), torch.full_like(reference, 1e-6))
    rel_err = abs_err / denom
    result = {
        "m": m,
        "n": n,
        "k": k,
        "dtype": str(dtype),
        "block_size_m": block_size_m,
        "block_size_n": block_size_n,
        "block_size_k": block_size_k,
        "grid": list(grid),
        "artifact_dir": str(case_dir),
        "max_abs_err": float(abs_err.max().item()),
        "max_rel_err": float(rel_err.max().item()),
        "pass": bool(torch.allclose(host_output, reference, atol=1e-2, rtol=1e-2)),
        "completed": True,
    }
    write_json(case_dir / "validation.json", result)
    return result


def build_case_error(case_dir: Path, args: argparse.Namespace, error: Exception):
    result = {
        "m": args.m,
        "n": args.n,
        "k": args.k,
        "dtype": str(torch.float32),
        "block_size_m": args.block_size_m,
        "block_size_n": args.block_size_n,
        "block_size_k": args.block_size_k,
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
    parser = argparse.ArgumentParser(description="Run a minimal Triton GEMM through the public riscv64-qemu backend.")
    parser.add_argument("--artifact-dir", default="artifacts/gemm", help="Output root for validation artifacts")
    parser.add_argument("--m", type=int, default=16, help="Rows of A/C")
    parser.add_argument("--n", type=int, default=16, help="Columns of B/C")
    parser.add_argument("--k", type=int, default=16, help="Columns of A / rows of B")
    parser.add_argument("--block-size-m", type=int, default=1, help="Scalar-cell smoke tile size along M")
    parser.add_argument("--block-size-n", type=int, default=1, help="Scalar-cell smoke tile size along N")
    parser.add_argument("--block-size-k", type=int, default=16, help="Tile size along K")
    parser.add_argument("--qemu-executable", default="", help="Optional qemu-riscv64 override")
    parser.add_argument("--qemu-cpu", default="", help="Optional QEMU CPU model/property string")
    parser.add_argument("--qemu-sysroot", default="", help="Optional QEMU sysroot override")
    parser.add_argument("--guest-trace", action="store_true", help="Enable guest trace logging")
    parser.add_argument("--print-results", action="store_true", help="Print torch/triton outputs and max diff")
    args = parser.parse_args()

    if not all(is_power_of_two(value) for value in (args.block_size_m, args.block_size_n, args.block_size_k)):
        raise SystemExit("block sizes must be positive powers of two")
    if args.block_size_m != 1 or args.block_size_n != 1:
        raise SystemExit("this scalar-cell GEMM smoke requires --block-size-m 1 --block-size-n 1")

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
        result = run_case(
            case_dir,
            args.m,
            args.n,
            args.k,
            args.block_size_m,
            args.block_size_n,
            args.block_size_k,
            args.print_results,
        )
    except Exception as error:
        result = build_case_error(case_dir, args, error)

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
