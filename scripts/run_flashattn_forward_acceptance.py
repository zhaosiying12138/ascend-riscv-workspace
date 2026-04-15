#!/usr/bin/env python3

import argparse
import contextlib
import importlib.util
import json
import math
import os
from pathlib import Path

import torch


def load_flash_attn_module(flash_attn_root: Path):
    module_path = flash_attn_root / "flash_attn" / "flash_attn_triton.py"
    spec = importlib.util.spec_from_file_location("flash_attn_triton_module", module_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def reference_flash_attn(q, k, v, causal: bool):
    scale = 1.0 / math.sqrt(q.shape[-1])
    q_ref = q.transpose(1, 2)
    k_ref = k.transpose(1, 2)
    v_ref = v.transpose(1, 2)
    scores = torch.matmul(q_ref, k_ref.transpose(-2, -1)) * scale
    if causal:
        sq = q.shape[1]
        sk = k.shape[1]
        mask = torch.triu(torch.ones((sq, sk), device=scores.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, v_ref)
    return out.transpose(1, 2).contiguous()


@contextlib.contextmanager
def emit_case_artifacts(mod, case_dir: Path):
    kernel = getattr(mod, "_fwd_kernel", None)
    if kernel is None or not hasattr(kernel, "run"):
        raise RuntimeError("official FlashAttention module does not expose a Triton _fwd_kernel.run entrypoint")

    original_run = kernel.run

    def run_with_artifacts(*args, **kwargs):
        kwargs.setdefault("emit_artifacts_dir", str(case_dir))
        return original_run(*args, **kwargs)

    kernel.run = run_with_artifacts
    try:
        yield
    finally:
        kernel.run = original_run


def run_case(mod, artifact_dir: Path, causal: bool):
    batch, heads, seqlen, d = 1, 2, 128, 64
    device = "cuda"
    dtype = torch.float16
    case_dir = artifact_dir / ("causal" if causal else "noncausal")
    case_dir.mkdir(parents=True, exist_ok=True)
    q = torch.randn((batch, seqlen, heads, d), device=device, dtype=dtype)
    k = torch.randn((batch, seqlen, heads, d), device=device, dtype=dtype)
    v = torch.randn((batch, seqlen, heads, d), device=device, dtype=dtype)
    with emit_case_artifacts(mod, case_dir):
        out, _, _ = mod._flash_attn_forward(q, k, v, bias=None, causal=causal, softmax_scale=None)
    ref = reference_flash_attn(q, k, v, causal)
    max_abs_err = float((out - ref).abs().max().item())
    denom = torch.maximum(ref.abs(), torch.full_like(ref, 1e-6))
    max_rel_err = float(((out - ref).abs() / denom).max().item())
    result = {
        "causal": causal,
        "shape": [batch, heads, seqlen, d],
        "dtype": str(dtype),
        "artifact_dir": str(case_dir),
        "max_abs_err": max_abs_err,
        "max_rel_err": max_rel_err,
    }
    (case_dir / "validation.json").write_text(json.dumps(result, indent=2))
    return result


def set_partition_env(var_name: str, value: str):
    if value:
        os.environ[var_name] = value
    else:
        os.environ.pop(var_name, None)


def main():
    parser = argparse.ArgumentParser(description="Run official FlashAttention forward acceptance cases.")
    parser.add_argument("--flash-attn-root", default="flash-attention", help="Path to the flash-attention repo")
    parser.add_argument("--artifact-dir", default="artifacts/flashattn-forward", help="Path to validation artifacts")
    parser.add_argument("--partition-workers", type=int, default=1, help="Number of QEMU partitions")
    parser.add_argument("--partition-axis", type=int, default=0, help="Tensor axis used for partitioning")
    parser.add_argument(
        "--partition-arg-names",
        default="",
        help="JSON array of kernel argument names to partition, if known",
    )
    parser.add_argument(
        "--partition-dependencies",
        default="",
        help="JSON array describing partition execution order dependencies",
    )
    parser.add_argument(
        "--partition-linkages",
        default="",
        help="JSON array describing producer/consumer partition linkages",
    )
    parser.add_argument(
        "--qemu-executable",
        default="",
        help="Optional qemu-riscv64 executable override for the public CPU backend path",
    )
    parser.add_argument(
        "--qemu-cpu",
        default="",
        help="Optional QEMU CPU model/property string passed through the public CPU backend path",
    )
    parser.add_argument(
        "--qemu-sysroot",
        default="",
        help="Optional QEMU sysroot override for the public CPU backend path",
    )
    parser.add_argument(
        "--guest-trace",
        action="store_true",
        help="Enable guest-side trace logging for QEMU public-path reruns",
    )
    parser.add_argument(
        "--target-features",
        default="",
        help="Optional RISC-V target feature override for the public CPU backend path",
    )
    parser.add_argument(
        "--riscv-vectorize-width",
        type=int,
        default=0,
        help="Optional fixed affine vector width override for the public CPU backend path",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for the official FlashAttention Triton forward entry point")

    os.environ.setdefault("TRITON_ACTIVE_BACKEND", "ascend")
    os.environ.setdefault("TRITON_CPU_BACKEND_ARCH", "riscv64-qemu")
    os.environ["TRITON_QEMU_PARTITION_WORKERS"] = str(max(1, args.partition_workers))
    os.environ["TRITON_QEMU_PARTITION_AXIS"] = str(args.partition_axis)
    set_partition_env("TRITON_QEMU_PARTITION_ARG_NAMES", args.partition_arg_names)
    set_partition_env("TRITON_QEMU_PARTITION_DEPENDENCIES", args.partition_dependencies)
    set_partition_env("TRITON_QEMU_PARTITION_LINKAGES", args.partition_linkages)
    set_partition_env("TRITON_QEMU_EXECUTABLE", args.qemu_executable)
    set_partition_env("TRITON_QEMU_CPU", args.qemu_cpu)
    set_partition_env("TRITON_QEMU_SYSROOT", args.qemu_sysroot)
    set_partition_env("TRITON_CPU_TARGET_FEATURES", args.target_features)
    set_partition_env(
        "TRITON_CPU_RISCV_VECTORIZE_WIDTH",
        str(args.riscv_vectorize_width) if args.riscv_vectorize_width > 0 else "",
    )
    if args.guest_trace:
        os.environ["TRITON_QEMU_GUEST_TRACE"] = "1"

    flash_attn_root = Path(args.flash_attn_root).resolve()
    artifact_dir = Path(args.artifact_dir).resolve()
    artifact_dir.mkdir(parents=True, exist_ok=True)

    mod = load_flash_attn_module(flash_attn_root)
    results = [
        run_case(mod, artifact_dir, causal=False),
        run_case(mod, artifact_dir, causal=True),
    ]
    (artifact_dir / "summary.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
