#!/usr/bin/env python3

import argparse
import json
import math
import os
from pathlib import Path

import torch
import triton
import triton.language as tl

DEFAULT_RISCV_TARGET_FEATURES = "+m,+a,+f,+d,+c,+v,+zvl128b,+zfh,+zvfh"
DEFAULT_VECADD_MAX_TILE_BYTES = 512


@triton.jit
def vecadd_kernel(
    a_ptr,
    b_ptr,
    output_ptr,
    n_elements,
    num_blocks,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_SIZE_SUB: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE * num_blocks
    base_offsets = tl.arange(0, BLOCK_SIZE_SUB)
    for _ in tl.range(0, num_blocks, num_stages=NUM_STAGES):
        block_end = block_start + BLOCK_SIZE
        for sub_block_start in tl.range(0, BLOCK_SIZE, BLOCK_SIZE_SUB):
            offsets = block_start + sub_block_start + base_offsets
            mask = (offsets < n_elements) & (offsets < block_end)
            a = tl.load(a_ptr + offsets, mask=mask)
            b = tl.load(b_ptr + offsets, mask=mask)
            output = a + b
            tl.store(output_ptr + offsets, output, mask=mask)
        block_start += BLOCK_SIZE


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


def floor_power_of_two(value: int):
    if value < 1:
        raise ValueError(f"Expected a positive integer, got {value}")
    return 1 << (int(value).bit_length() - 1)


def get_effective_target_features():
    return os.environ.get("TRITON_CPU_TARGET_FEATURES", "").strip() or DEFAULT_RISCV_TARGET_FEATURES


def get_tensor_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def parse_target_features(target_features: str):
    enabled = {}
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
        enabled[feature] = sign != "-"
    return enabled


def parse_zvl_bits(target_features: str):
    for feature, enabled in parse_target_features(target_features).items():
        if not enabled:
            continue
        if feature.startswith("zvl") and feature.endswith("b"):
            payload = feature[3:-1]
            if payload.isdigit():
                return int(payload)
    return 128


def infer_vectorize_width(dtype, target_features: str):
    features = parse_target_features(target_features)
    if not features.get("v", False):
        return 1
    if dtype == torch.float16 and not (features.get("zfh", False) and features.get("zvfh", False)):
        return 1

    element_bits = torch.finfo(dtype).bits if dtype.is_floating_point else torch.iinfo(dtype).bits
    lane_width = max(1, parse_zvl_bits(target_features) // max(8, element_bits))
    lane_width = 1 << int(math.floor(math.log2(lane_width)))
    return max(1, lane_width)


def choose_inner_block_size(dtype, block_size: int):
    if block_size < 1:
        raise ValueError(f"--block-size must be positive, got {block_size}")
    override = os.environ.get("TRITON_VECADD_BLOCK_SIZE_SUB", "").strip()
    if override:
        candidate = max(1, min(block_size, int(override)))
        return floor_power_of_two(candidate)

    target_features = get_effective_target_features()
    vector_width = infer_vectorize_width(dtype, target_features)
    element_size = torch.empty((), dtype=dtype).element_size()
    max_tile_bytes = int(os.environ.get("TRITON_VECADD_MAX_TILE_BYTES", str(DEFAULT_VECADD_MAX_TILE_BYTES)))
    max_tile_elems = max(vector_width, max_tile_bytes // max(1, element_size))
    inner_block_size = min(block_size, max_tile_elems)
    return floor_power_of_two(max(1, inner_block_size))


def snapshot_case_metadata_paths(case_dir: Path):
    if not case_dir.exists():
        return set()
    return {path.resolve() for path in case_dir.glob("*/metadata.json")}


def get_current_case_metadata_path(case_dir: Path, previous_paths):
    metadata_candidates = list(case_dir.glob("*/metadata.json"))
    if not metadata_candidates:
        return None
    previous_paths = {Path(path).resolve() for path in previous_paths}
    fresh_candidates = [path for path in metadata_candidates if path.resolve() not in previous_paths]
    if fresh_candidates:
        metadata_candidates = fresh_candidates
    return max(metadata_candidates, key=lambda path: (path.stat().st_mtime_ns, str(path)))


def load_case_metadata(case_dir: Path, previous_paths):
    metadata_path = get_current_case_metadata_path(case_dir, previous_paths)
    if metadata_path is None:
        return {}
    return json.loads(metadata_path.read_text())


def get_reported_vectorize_width(metadata: dict, dtype):
    width = int(metadata.get("riscv_vectorize_width", 0) or 0)
    if width > 0:
        return width
    return infer_vectorize_width(dtype, metadata.get("target_features", get_effective_target_features()))


def safe_choose_inner_block_size(dtype, block_size: int):
    try:
        return choose_inner_block_size(dtype, block_size), None
    except Exception as error:
        return None, f"{type(error).__name__}: {error}"


def safe_load_case_metadata(case_dir: Path, previous_metadata_paths):
    try:
        return load_case_metadata(case_dir, previous_metadata_paths), None
    except Exception as error:
        return {}, f"{type(error).__name__}: {error}"


def run_case(
    case_dir: Path,
    size: int,
    block_size: int,
    num_blocks: int,
    num_stages: int,
    previous_metadata_paths,
    print_results: bool,
):
    dtype_name = os.environ.get("TRITON_VECADD_DTYPE", "float16").strip().lower()
    dtype_map = {
        "float16": torch.float16,
        "float32": torch.float32,
    }
    if dtype_name not in dtype_map:
        raise ValueError(f"Unsupported TRITON_VECADD_DTYPE={dtype_name!r}")
    dtype = dtype_map[dtype_name]
    inner_block_size = choose_inner_block_size(dtype, block_size)
    device = get_tensor_device()
    a = torch.randn(size, device=device, dtype=dtype)
    b = torch.randn(size, device=device, dtype=dtype)
    output = torch.empty_like(a)
    grid = (triton.cdiv(size, block_size * num_blocks), 1)
    vecadd_kernel[grid](
        a,
        b,
        output,
        size,
        num_blocks,
        BLOCK_SIZE=block_size,
        BLOCK_SIZE_SUB=inner_block_size,
        NUM_STAGES=num_stages,
        emit_artifacts_dir=str(case_dir),
    )
    reference = a + b
    output_torch = reference.detach().cpu()
    output_triton = output.detach().cpu()
    if print_results:
        print(output_torch)
        print(output_triton)
        print(
            "The maximum difference between torch and triton is "
            f"{torch.max(torch.abs(output_torch - output_triton))}"
        )
    max_abs_err = float((output - reference).abs().max().item())
    denom = torch.maximum(reference.abs(), torch.full_like(reference, 1e-6))
    max_rel_err = float(((output - reference).abs() / denom).max().item())
    metadata = load_case_metadata(case_dir, previous_metadata_paths)
    result = {
        "size": size,
        "dtype": str(dtype),
        "block_size": block_size,
        "block_size_sub": inner_block_size,
        "num_blocks": num_blocks,
        "num_stages": num_stages,
        "grid": list(grid),
        "artifact_dir": str(case_dir),
        "target_features": metadata.get("target_features", get_effective_target_features()),
        "riscv_vectorize_width": get_reported_vectorize_width(metadata, dtype),
        "max_abs_err": max_abs_err,
        "max_rel_err": max_rel_err,
        "pass": max_abs_err == 0.0 and max_rel_err == 0.0,
        "completed": True,
    }
    write_json(case_dir / "validation.json", result)
    return result


def build_case_error(
    case_dir: Path,
    size: int,
    block_size: int,
    num_blocks: int,
    num_stages: int,
    error: Exception,
    previous_metadata_paths,
):
    dtype_name = os.environ.get("TRITON_VECADD_DTYPE", "float16").strip().lower()
    dtype_map = {
        "float16": torch.float16,
        "float32": torch.float32,
    }
    dtype = dtype_map.get(dtype_name, torch.float16)
    inner_block_size, inner_block_size_error = safe_choose_inner_block_size(dtype, block_size)
    metadata, metadata_error = safe_load_case_metadata(case_dir, previous_metadata_paths)
    result = {
        "size": size,
        "dtype": str(dtype),
        "block_size": block_size,
        "block_size_sub": inner_block_size,
        "num_blocks": num_blocks,
        "num_stages": num_stages,
        "artifact_dir": str(case_dir),
        "target_features": metadata.get("target_features", get_effective_target_features()),
        "riscv_vectorize_width": get_reported_vectorize_width(metadata, dtype),
        "max_abs_err": None,
        "max_rel_err": None,
        "pass": False,
        "completed": False,
        "error": f"{type(error).__name__}: {error}",
    }
    error_context = {}
    if inner_block_size_error is not None:
        error_context["block_size_sub_error"] = inner_block_size_error
    if metadata_error is not None:
        error_context["metadata_error"] = metadata_error
    if error_context:
        result["error_context"] = error_context
    write_json(case_dir / "validation.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description="Run a minimal Triton vecadd through the public riscv64-qemu backend.")
    parser.add_argument("--artifact-dir", default="artifacts/vecadd", help="Output root for validation artifacts")
    parser.add_argument("--size", type=int, default=4096, help="Number of elements")
    parser.add_argument("--block-size", type=int, default=256, help="Elements processed per program instance")
    parser.add_argument("--num-blocks", type=int, default=4, help="Loop trip count inside the kernel")
    parser.add_argument("--num-stages", type=int, default=3, help="Pipeline stages used by tl.range")
    parser.add_argument("--qemu-executable", default="", help="Optional qemu-riscv64 override")
    parser.add_argument("--qemu-cpu", default="", help="Optional QEMU CPU model/property string")
    parser.add_argument("--qemu-sysroot", default="", help="Optional QEMU sysroot override")
    parser.add_argument("--guest-trace", action="store_true", help="Enable guest trace logging")
    parser.add_argument("--print-results", action="store_true", help="Print torch/triton outputs and max diff")
    args = parser.parse_args()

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
    previous_metadata_paths = snapshot_case_metadata_paths(case_dir)
    try:
        result = run_case(
            case_dir,
            args.size,
            args.block_size,
            args.num_blocks,
            args.num_stages,
            previous_metadata_paths,
            args.print_results,
        )
    except Exception as error:
        result = build_case_error(
            case_dir,
            args.size,
            args.block_size,
            args.num_blocks,
            args.num_stages,
            error,
            previous_metadata_paths,
        )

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
