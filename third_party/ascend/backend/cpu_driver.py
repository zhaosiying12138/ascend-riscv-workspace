# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

from triton.runtime.cache import get_cache_manager, get_dump_manager
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import numbers
import tempfile
import os
import sysconfig
import subprocess
import importlib
import struct
from typing import List

import numpy as np
import torch
from triton.backends.ascend.utils import _get_llvm_path
from triton.backends.compiler import GPUTarget


def _is_riscv_qemu_mode(metadata) -> bool:
    target_triple = getattr(metadata, "target_triple", "")
    return target_triple.startswith("riscv64")


def _env_flag_enabled(name: str) -> bool:
    return os.getenv(name, "").strip().lower() not in ("", "0", "false", "no")


def _normalize_asm_source(kernel):
    return kernel if isinstance(kernel, str) else kernel.decode("utf-8")


def _riscv_march_from_target_features(target_features):
    if not target_features:
        return "rv64gcv_zvl128b"

    enabled_features = {}
    feature_order = []
    for raw_feature in str(target_features).split(","):
        feature = raw_feature.strip()
        if not feature:
            continue
        sign = "+"
        if feature[0] in "+-":
            sign = feature[0]
            feature = feature[1:]
        if not feature:
            continue
        if feature not in enabled_features:
            feature_order.append(feature)
        enabled_features[feature] = sign != "-"

    march = "rv64gc"
    if enabled_features.get("v", False):
        march += "v"

    extra_extensions = []
    for feature in feature_order:
        if not enabled_features.get(feature, False):
            continue
        if feature in {"m", "a", "f", "d", "c", "v"}:
            continue
        extra_extensions.append(feature)
    if extra_extensions:
        march += "_" + "_".join(extra_extensions)
    return march


def _get_riscv_clang_march(packed_metadata):
    march = packed_metadata.get("clang_march", "")
    if march:
        return march
    return _riscv_march_from_target_features(packed_metadata.get("target_features", ""))


def _riscv_guest_has_zfh(packed_metadata):
    target_features = packed_metadata.get("target_features", "")
    if target_features:
        has_zfh = None
        for raw_feature in str(target_features).split(","):
            feature = raw_feature.strip()
            if not feature:
                continue
            sign = "+"
            if feature[0] in "+-":
                sign = feature[0]
                feature = feature[1:]
            if feature == "zfh":
                has_zfh = sign != "-"
        if has_zfh is not None:
            return has_zfh
    return "_zfh" in f"_{_get_riscv_clang_march(packed_metadata)}"


def _guest_memref_dense_row_major_strides(sizes):
    running_stride = 1
    strides = [0] * len(sizes)
    for axis in range(len(sizes) - 1, -1, -1):
        strides[axis] = running_stride
        running_stride *= int(sizes[axis])
    return strides


def _guest_memref_required_bytes_from_data_ptr(sizes, strides, elem_size):
    if elem_size <= 0:
        return None
    if len(sizes) != len(strides):
        raise ValueError("sizes/strides length mismatch")
    if any(int(size) < 0 for size in sizes):
        return None
    if any(int(size) == 0 for size in sizes):
        return 0
    if any(int(stride) <= 0 for stride in strides):
        return None
    last_element_index = 0
    for size, stride in zip(sizes, strides):
        last_element_index += (int(size) - 1) * int(stride)
    return last_element_index * int(elem_size) + int(elem_size)


def _guest_memref_copy_repair_strides(dst_sizes, dst_strides, elem_size, *, alloc_size=None, alloc_offset=0):
    dense = _guest_memref_dense_row_major_strides(dst_sizes)
    if any(int(stride) <= 0 for stride in dst_strides):
        return dense
    required_bytes = _guest_memref_required_bytes_from_data_ptr(dst_sizes, dst_strides, elem_size)
    if required_bytes is None:
        return dense
    if alloc_size is None:
        return None
    if int(alloc_offset) < 0 or int(alloc_size) < 0:
        return dense
    if int(alloc_offset) + required_bytes > int(alloc_size):
        return dense
    return None


_GUEST_MALLOC_RETURN_REWRITE_RULES = (
    {
        "caller_ra": 0x1314C,
        "size": 32832,
        "resume_ra": 0x131B8,
        "raw_slot_offset": -472,
        "aligned_slot_offset": -144,
    },
    {
        "caller_ra": 0x15BB2,
        "size": 32832,
        "resume_ra": 0x15C26,
        "raw_slot_offset": -472,
        "aligned_slot_offset": -144,
    },
    {
        "caller_ra": 0x13BAC,
        "size": 32832,
        "resume_ra": 0x13C06,
        "raw_slot_offset": -568,
        "aligned_slot_offset": -216,
    },
)


def _get_riscv_guest_helper_sources(packed_metadata):
    if _riscv_guest_has_zfh(packed_metadata):
        return []
    backend_dir = Path(__file__).resolve().parent
    return [
        backend_dir / "riscv_guest_truncsfhf2_bits.c",
        backend_dir / "riscv_guest_fp16_wrappers.S",
    ]


def _guest_malloc_return_site_rewrite(size, caller_ra):
    size = int(size)
    caller_ra = int(caller_ra)
    for rule in _GUEST_MALLOC_RETURN_REWRITE_RULES:
        if size == rule["size"] and caller_ra == rule["caller_ra"]:
            return dict(rule)
    return None


def _get_clang_riscv_args(packed_metadata):
    march = _get_riscv_clang_march(packed_metadata)
    args = [
        "--target=riscv64-unknown-linux-gnu",
        "-fuse-ld=lld",
        "-nostdlib",
        "-nostartfiles",
        "-static",
        "-Wl,-e,_start",
        "-Wl,--build-id=none",
        f"-march={march}",
    ]
    target_sysroot = packed_metadata.get("target_sysroot", "")
    if target_sysroot:
        args.append(f"--sysroot={target_sysroot}")
    target_abi = packed_metadata.get("target_abi", "")
    if target_abi:
        args.append(f"-mabi={target_abi}")
    return args


def _get_riscv_guest_link_args(packed_metadata):
    # This workspace ships neither RISC-V compiler-rt builtins nor cross-libgcc,
    # so link only against the explicit sysroot static libc/libm set.
    args = []
    target_sysroot = packed_metadata.get("target_sysroot", "")
    if target_sysroot:
        for lib_dir in (Path(target_sysroot) / "lib", Path(target_sysroot) / "usr" / "lib"):
            if lib_dir.is_dir():
                args.append(f"-L{lib_dir}")
    args.extend(["-lc", "-lm"])
    return args


def _ensure_executable_guest_elf(path):
    current_mode = os.stat(path).st_mode
    execute_bits = 0o111
    if current_mode & execute_bits != execute_bits:
        os.chmod(path, current_mode | execute_bits)
    return path


def _scalar_arg_bits(value, ty: str) -> int:
    if ty in ("i1", "i8", "i16", "i32", "i64", "u32", "u64"):
        return int(value) & 0xFFFFFFFFFFFFFFFF
    if ty in ("fp32", "f32"):
        return struct.unpack("<I", struct.pack("<f", float(value)))[0]
    if ty == "fp64":
        return struct.unpack("<Q", struct.pack("<d", float(value)))[0]
    if ty in ("fp16", "bf16"):
        tensor = torch.tensor([float(value)], dtype=torch.float16)
        return int(tensor.view(torch.uint16)[0].item())
    raise NotImplementedError(f"Unsupported scalar type for RISCV guest runner: {ty}")


def _write_tensor_bytes(path: Path, tensor: torch.Tensor):
    host_tensor = tensor.detach().cpu().contiguous()
    path.write_bytes(host_tensor.view(torch.uint8).numpy().tobytes())
    return host_tensor


def _read_tensor_bytes(path: Path, original: torch.Tensor, host_template: torch.Tensor):
    raw = path.read_bytes()
    byte_tensor = torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy())
    updated = host_template.clone()
    updated_bytes = updated.view(torch.uint8).reshape(-1)
    expected_num_bytes = updated_bytes.numel()
    if byte_tensor.numel() != expected_num_bytes:
        raise RuntimeError(
            f"Unexpected output size for {path}: got {byte_tensor.numel()} bytes, "
            f"expected {expected_num_bytes}"
        )
    updated_bytes.copy_(byte_tensor)
    with torch.no_grad():
        original.copy_(updated.to(device=original.device, dtype=original.dtype))


def _parse_partition_json(raw_value, default):
    if not raw_value:
        return default
    if isinstance(raw_value, str):
        return json.loads(raw_value)
    return raw_value


class PartitionRejectionError(RuntimeError):
    def __init__(self, code: str, message: str, details=None):
        super().__init__(message)
        self.code = code
        self.details = details or {}


def _raise_partition_rejection(code: str, message: str, **details):
    raise PartitionRejectionError(code, message, details)


def _parse_partition_metadata_json(raw_value, default, *, field_name: str):
    try:
        return _parse_partition_json(raw_value, default)
    except json.JSONDecodeError as error:
        _raise_partition_rejection(
            "invalid_partition_json",
            f"Invalid partition JSON in '{field_name}': {error}",
            field=field_name,
            raw_value=raw_value,
            error=str(error),
        )


def _partition_artifact_json_value(raw_value, default):
    try:
        return _parse_partition_json(raw_value, default)
    except json.JSONDecodeError:
        return raw_value if raw_value not in (None, "") else default


def _partition_artifact_int_value(value, default=None):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        return default
    return int(value)


def _coerce_partition_integer(
    value,
    *,
    field_name: str,
    code: str,
    record_index=None,
    record=None,
):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        _raise_partition_rejection(
            code,
            f"Partition field '{field_name}' must be a non-negative JSON integer",
            field=field_name,
            record_index=record_index,
            record=record,
            value=value,
        )
    return int(value)


def _partition_arg_descriptor_map(packed_metadata):
    descriptors = packed_metadata.get("arg_descriptors", [])
    return {
        int(desc["arg_index"]): desc
        for desc in descriptors
        if isinstance(desc, dict) and "arg_index" in desc
    }


def _partition_arg_display_name(arg_index: int, packed_metadata):
    descriptor = _partition_arg_descriptor_map(packed_metadata).get(arg_index, {})
    if descriptor.get("name"):
        return descriptor["name"]
    arg_names = packed_metadata.get("arg_names", [])
    if arg_index < len(arg_names):
        return arg_names[arg_index]
    return f"arg{arg_index}"


def _emit_partition_rejection_artifact(
    packed_metadata,
    error: PartitionRejectionError,
    partition_count: int,
    dependencies,
    linkages,
):
    payload = {
        "code": error.code,
        "message": str(error),
        "partition_count": _partition_artifact_int_value(partition_count),
        "partition_count_raw": packed_metadata.get("qemu_partition_workers", 1),
        "partition_axis": _partition_artifact_int_value(
            packed_metadata.get("qemu_partition_axis", 0)
        ),
        "partition_axis_raw": packed_metadata.get("qemu_partition_axis", 0),
        "partition_arg_names": _partition_artifact_json_value(
            packed_metadata.get("qemu_partition_arg_names_json", ""), []
        ),
        "partition_arg_indices": _partition_artifact_json_value(
            packed_metadata.get("qemu_partition_arg_indices_json", ""), []
        ),
        "dependencies": dependencies,
        "linkages": linkages,
        "details": error.details,
    }
    _emit_runtime_artifact(
        packed_metadata,
        "partition_rejection.json",
        json.dumps(payload, indent=2),
        binary=False,
    )


def _get_partition_arg_indices(signature_items, packed_metadata):
    raw_names = _parse_partition_metadata_json(
        packed_metadata.get("qemu_partition_arg_names_json", ""),
        [],
        field_name="qemu_partition_arg_names_json",
    )
    if raw_names:
        if not isinstance(raw_names, list) or any(not isinstance(name, str) for name in raw_names):
            _raise_partition_rejection(
                "invalid_partition_arg_names",
                "Partition arg names metadata must be a JSON array of strings",
                raw_value=raw_names,
            )
        arg_descriptors = packed_metadata.get("arg_descriptors", [])
        name_to_index = {
            desc["name"]: int(desc["arg_index"])
            for desc in arg_descriptors
            if isinstance(desc, dict) and desc.get("name")
        }
        missing = [name for name in raw_names if name not in name_to_index]
        if missing:
            _raise_partition_rejection(
                "unknown_partition_arg_names",
                f"Unknown partition arg names: {missing}",
                missing=missing,
            )
        return {name_to_index[name] for name in raw_names}
    raw_indices = _parse_partition_metadata_json(
        packed_metadata.get("qemu_partition_arg_indices_json", ""),
        [],
        field_name="qemu_partition_arg_indices_json",
    )
    if raw_indices:
        if not isinstance(raw_indices, list):
            _raise_partition_rejection(
                "invalid_partition_arg_indices",
                "Partition arg indices metadata must be a JSON array of non-negative integers",
                raw_value=raw_indices,
            )
        indices = {
            _coerce_partition_non_negative_int(
                idx,
                field_name="arg_index",
                code="invalid_partition_arg_indices",
                record_index=record_index,
                record=raw_indices,
            )
            for record_index, idx in enumerate(raw_indices)
        }
        invalid = sorted(idx for idx in indices if idx < 0 or idx >= len(signature_items))
        if invalid:
            _raise_partition_rejection(
                "invalid_partition_arg_indices",
                f"Partition arg indices out of range: {invalid}",
                invalid_indices=invalid,
            )
        return indices
    return {
        arg_index
        for arg_index, (_, ty) in enumerate(signature_items)
        if ty.startswith("*")
    }


def _compute_partition_slice(dim_size: int, partition_id: int, partition_count: int):
    base = dim_size // partition_count
    rem = dim_size % partition_count
    part_size = base + (1 if partition_id < rem else 0)
    start = partition_id * base + min(partition_id, rem)
    return start, part_size


def _contiguous_strides_for_shape(shape):
    strides = [0] * len(shape)
    running = 1
    for axis in range(len(shape) - 1, -1, -1):
        strides[axis] = running
        running *= max(1, int(shape[axis]))
    return strides


def _rewrite_partition_head_axis_stride_scalars(
    partition_args_by_id,
    partition_id: int,
    tensor_name: str,
    sliced_shape,
    scalar_arg_indices,
):
    stride_name_map = {
        "q": {"stride_qb": 0, "stride_qh": 2, "stride_qm": 1},
        "k": {"stride_kb": 0, "stride_kh": 2, "stride_kn": 1},
        "v": {"stride_vb": 0, "stride_vh": 2, "stride_vn": 1},
        "out": {"stride_ob": 0, "stride_oh": 2, "stride_om": 1},
    }
    lower_name = tensor_name.lower()
    if lower_name not in stride_name_map:
        return
    contiguous_strides = _contiguous_strides_for_shape(list(sliced_shape))
    for scalar_name, axis in stride_name_map[lower_name].items():
        arg_index = scalar_arg_indices.get(scalar_name)
        if arg_index is None or axis >= len(contiguous_strides):
            continue
        partition_args_by_id[partition_id][arg_index] = int(contiguous_strides[axis])


def _resolve_partition_default_axis(packed_metadata):
    axis = _coerce_partition_non_negative_int(
        packed_metadata.get("qemu_partition_axis", 0),
        field_name="qemu_partition_axis",
        code="invalid_partition_axis_metadata",
        record_index=None,
        record={"qemu_partition_axis": packed_metadata.get("qemu_partition_axis", 0)},
    )
    return axis


def _resolve_partition_axis(arg_index: int, tensor: torch.Tensor, packed_metadata):
    default_axis = _resolve_partition_default_axis(packed_metadata)
    descriptor = _partition_arg_descriptor_map(packed_metadata).get(arg_index, {})
    arg_name = str(descriptor.get("name") or descriptor.get("arg_key") or "").lower()
    if arg_name in {"q", "k", "v", "out"} and tensor.dim() > 2:
        return 2, True
    if arg_name in {"lse", "tmp"} and tensor.dim() > 1:
        return 1, True
    if tensor.dim() == 0:
        _raise_partition_rejection(
            "scalar_partition_arg",
            f"Cannot partition scalar tensor argument {arg_index}",
            arg_index=arg_index,
            name=_partition_arg_display_name(arg_index, packed_metadata),
        )
    if default_axis < 0 or default_axis >= tensor.dim():
        _raise_partition_rejection(
            "invalid_partition_axis",
            (
                f"Partition axis {default_axis} is invalid for argument {arg_index} "
                f"with rank {tensor.dim()}"
            ),
            arg_index=arg_index,
            name=_partition_arg_display_name(arg_index, packed_metadata),
            axis=default_axis,
            rank=tensor.dim(),
        )
    return default_axis, False


def _slice_tensor_partition(tensor: torch.Tensor, axis: int, partition_id: int, partition_count: int):
    if tensor.dim() == 0:
        _raise_partition_rejection("scalar_partition_arg", "Cannot partition a scalar tensor argument")
    if axis < 0 or axis >= tensor.dim():
        _raise_partition_rejection(
            "invalid_partition_axis",
            f"Partition axis {axis} is invalid for tensor rank {tensor.dim()}",
            axis=axis,
            rank=tensor.dim(),
        )
    dim_size = tensor.shape[axis]
    start, part_size = _compute_partition_slice(dim_size, partition_id, partition_count)
    return tensor.narrow(axis, start, part_size)


def _resolve_partition_worker_count(packed_metadata):
    partition_count = _coerce_partition_integer(
        packed_metadata.get("qemu_partition_workers", 1),
        field_name="qemu_partition_workers",
        code="invalid_partition_worker_count",
        record_index=None,
        record={"qemu_partition_workers": packed_metadata.get("qemu_partition_workers", 1)},
    )
    if partition_count < 1:
        _raise_partition_rejection(
            "invalid_partition_worker_count",
            "Partition worker count must be at least 1",
            field="qemu_partition_workers",
            value=partition_count,
        )
    return partition_count


def _build_partition_execution_plan(signature_items, args, packed_metadata, gridX, gridY, gridZ):
    partition_count = _resolve_partition_worker_count(packed_metadata)
    partition_arg_indices = sorted(_get_partition_arg_indices(signature_items, packed_metadata))
    partition_arg_names = [
        _partition_arg_display_name(arg_index, packed_metadata) for arg_index in partition_arg_indices
    ]
    partition_args_by_id = {partition_id: list(args) for partition_id in range(partition_count)}
    worker_plans = {
        partition_id: {
            "partition_id": partition_id,
            "launch_grid": [int(gridX), int(gridY), int(gridZ)],
            "dependencies": [],
            "linkages": [],
            "arg_slices": [],
        }
        for partition_id in range(partition_count)
    }
    descriptor_map = _partition_arg_descriptor_map(packed_metadata)
    scalar_arg_indices = {
        str(desc.get("name", "")).lower(): int(desc["arg_index"])
        for desc in packed_metadata.get("arg_descriptors", [])
        if isinstance(desc, dict)
        and desc.get("name") is not None
        and desc.get("arg_index") is not None
    }
    nheads_arg_index = next(
        (
            int(desc["arg_index"])
            for desc in packed_metadata.get("arg_descriptors", [])
            if isinstance(desc, dict) and str(desc.get("name", "")).lower() == "nheads"
        ),
        None,
    )
    batch_size = None
    saw_partition_tensor = False
    for arg_index, ((_, ty), arg) in enumerate(zip(signature_items, args)):
        if arg_index not in partition_arg_indices:
            continue
        if not ty.startswith("*"):
            _raise_partition_rejection(
                "scalar_partition_arg",
                f"Cannot partition non-pointer argument {arg_index}",
                arg_index=arg_index,
                name=_partition_arg_display_name(arg_index, packed_metadata),
            )
        if arg is None:
            continue
        if not isinstance(arg, torch.Tensor):
            _raise_partition_rejection(
                "non_tensor_partition_arg",
                f"Partitioned RISCV launcher expects tensor arguments for pointer parameter {arg_index}",
                arg_index=arg_index,
                name=_partition_arg_display_name(arg_index, packed_metadata),
            )
        saw_partition_tensor = True
        axis, partitions_head_dim = _resolve_partition_axis(arg_index, arg, packed_metadata)
        arg_name = _partition_arg_display_name(arg_index, packed_metadata)
        descriptor = descriptor_map.get(arg_index, {})
        global_shape = list(arg.shape)
        if partitions_head_dim:
            if batch_size is None:
                batch_size = int(arg.shape[0])
            elif batch_size != int(arg.shape[0]):
                _raise_partition_rejection(
                    "inconsistent_partition_batch",
                    "Partitioned head-axis tensors disagree on batch dimension",
                    arg_index=arg_index,
                    name=arg_name,
                    expected_batch=batch_size,
                    actual_batch=int(arg.shape[0]),
                )
        for partition_id in range(partition_count):
            start, part_size = _compute_partition_slice(int(arg.shape[axis]), partition_id, partition_count)
            sliced = _slice_tensor_partition(arg, axis, partition_id, partition_count)
            partition_args_by_id[partition_id][arg_index] = sliced
            worker_plan = worker_plans[partition_id]
            worker_plan["arg_slices"].append(
                {
                    "arg_index": arg_index,
                    "name": arg_name,
                    "kind": descriptor.get("kind", "tensor"),
                    "axis": axis,
                    "global_shape": global_shape,
                    "slice_start": start,
                    "slice_size": part_size,
                    "local_shape": list(sliced.shape),
                    "partitions_head_dim": partitions_head_dim,
                }
            )
            if partitions_head_dim:
                _rewrite_partition_head_axis_stride_scalars(
                    partition_args_by_id,
                    partition_id,
                    arg_name,
                    list(sliced.shape),
                    scalar_arg_indices,
                )
                local_nheads = int(sliced.shape[axis])
                if "local_nheads" in worker_plan and worker_plan["local_nheads"] != local_nheads:
                    _raise_partition_rejection(
                        "inconsistent_local_nheads",
                        "Partitioned head-axis tensors disagree on local nheads",
                        partition_id=partition_id,
                        arg_index=arg_index,
                        name=arg_name,
                        expected_local_nheads=worker_plan["local_nheads"],
                        actual_local_nheads=local_nheads,
                    )
                worker_plan["local_nheads"] = local_nheads
    if not saw_partition_tensor:
        _raise_partition_rejection(
            "missing_partition_tensors",
            "Partitioned launch did not resolve any tensor arguments to slice",
            partition_arg_indices=partition_arg_indices,
            partition_arg_names=partition_arg_names,
        )
    for partition_id, worker_plan in worker_plans.items():
        if batch_size is not None and "local_nheads" in worker_plan:
            worker_plan["launch_grid"][1] = int(batch_size * worker_plan["local_nheads"])
            if nheads_arg_index is not None:
                partition_args_by_id[partition_id][nheads_arg_index] = int(worker_plan["local_nheads"])
    return partition_args_by_id, {
        "partition_count": partition_count,
        "original_grid": [int(gridX), int(gridY), int(gridZ)],
        "partition_arg_indices": partition_arg_indices,
        "partition_arg_names": partition_arg_names,
        "dependencies": [],
        "linkages": [],
        "workers": [worker_plans[partition_id] for partition_id in range(partition_count)],
    }


def _coerce_partition_non_negative_int(value, *, field_name: str, code: str, record_index: int, record):
    coerced = _coerce_partition_integer(
        value,
        field_name=field_name,
        code=code,
        record_index=record_index,
        record=record,
    )
    if coerced < 0:
        _raise_partition_rejection(
            code,
            f"Partition field '{field_name}' must be non-negative",
            field=field_name,
            record_index=record_index,
            record=record,
            value=coerced,
        )
    return coerced


def _normalize_partition_dependencies(raw_dependencies):
    if raw_dependencies in (None, ""):
        return []
    if not isinstance(raw_dependencies, list):
        _raise_partition_rejection(
            "invalid_partition_dependency_record",
            "Partition dependencies must be a JSON array",
            record=raw_dependencies,
        )
    dependencies = []
    for record_index, record in enumerate(raw_dependencies):
        if not isinstance(record, (list, tuple)) or len(record) != 2:
            _raise_partition_rejection(
                "invalid_partition_dependency_record",
                "Partition dependency records must be 2-element integer pairs",
                record_index=record_index,
                record=record,
            )
        producer = _coerce_partition_non_negative_int(
            record[0],
            field_name="producer_partition",
            code="invalid_partition_dependency_record",
            record_index=record_index,
            record=record,
        )
        consumer = _coerce_partition_non_negative_int(
            record[1],
            field_name="consumer_partition",
            code="invalid_partition_dependency_record",
            record_index=record_index,
            record=record,
        )
        dependencies.append((producer, consumer))
    return dependencies


def _normalize_partition_linkages(raw_linkages):
    if raw_linkages in (None, ""):
        return []
    if not isinstance(raw_linkages, list):
        _raise_partition_rejection(
            "invalid_partition_linkage_record",
            "Partition linkages must be a JSON array",
            record=raw_linkages,
        )
    required_fields = (
        "producer_partition",
        "consumer_partition",
        "producer_arg_index",
        "consumer_arg_index",
    )
    linkages = []
    for record_index, record in enumerate(raw_linkages):
        if not isinstance(record, dict):
            _raise_partition_rejection(
                "invalid_partition_linkage_record",
                "Partition linkage records must be JSON objects",
                record_index=record_index,
                record=record,
            )
        missing_fields = [field for field in required_fields if field not in record]
        if missing_fields:
            _raise_partition_rejection(
                "invalid_partition_linkage_record",
                f"Partition linkage record is missing required fields: {missing_fields}",
                record_index=record_index,
                record=record,
                missing_fields=missing_fields,
            )
        linkages.append(
            {
                field: _coerce_partition_non_negative_int(
                    record[field],
                    field_name=field,
                    code="invalid_partition_linkage_record",
                    record_index=record_index,
                    record=record,
                )
                for field in required_fields
            }
        )
    return linkages


def _build_partition_waves(partition_count: int, dependencies):
    deps_by_consumer = {partition_id: set() for partition_id in range(partition_count)}
    users_by_producer = {partition_id: set() for partition_id in range(partition_count)}
    for producer, consumer in dependencies:
        producer = int(producer)
        consumer = int(consumer)
        if producer not in deps_by_consumer or consumer not in deps_by_consumer:
            _raise_partition_rejection(
                "invalid_partition_dependency",
                f"Partition dependency ({producer}, {consumer}) is out of range",
                producer_partition=producer,
                consumer_partition=consumer,
                partition_count=partition_count,
            )
        deps_by_consumer[consumer].add(producer)
        users_by_producer[producer].add(consumer)

    remaining = {partition_id: len(deps) for partition_id, deps in deps_by_consumer.items()}
    ready = sorted([partition_id for partition_id, dep_count in remaining.items() if dep_count == 0])
    waves = []
    visited = 0
    while ready:
        current_wave = ready
        waves.append(current_wave)
        next_ready = []
        for producer in current_wave:
            visited += 1
            for consumer in sorted(users_by_producer[producer]):
                remaining[consumer] -= 1
                if remaining[consumer] == 0:
                    next_ready.append(consumer)
        ready = sorted(next_ready)
    if visited != partition_count:
        _raise_partition_rejection(
            "partition_dependency_cycle",
            "Partition dependency graph contains a cycle",
            dependencies=dependencies,
        )
    return waves


def _validate_partition_linkages(partition_args_by_id, linkages, waves):
    partition_to_wave = {}
    for wave_index, wave in enumerate(waves):
        for partition_id in wave:
            partition_to_wave[int(partition_id)] = wave_index
    for linkage in linkages:
        producer_partition = int(linkage["producer_partition"])
        consumer_partition = int(linkage["consumer_partition"])
        producer_arg_index = int(linkage["producer_arg_index"])
        consumer_arg_index = int(linkage["consumer_arg_index"])
        if producer_partition not in partition_args_by_id or consumer_partition not in partition_args_by_id:
            _raise_partition_rejection(
                "invalid_partition_linkage_partition",
                (
                    f"Partition linkage ({producer_partition} -> {consumer_partition}) "
                    "references an invalid partition"
                ),
                producer_partition=producer_partition,
                consumer_partition=consumer_partition,
                linkage=linkage,
            )
        if producer_partition == consumer_partition:
            _raise_partition_rejection(
                "self_partition_linkage",
                "Partition linkage must connect distinct producer and consumer partitions",
                linkage=linkage,
            )
        if producer_arg_index < 0 or consumer_arg_index < 0:
            _raise_partition_rejection(
                "invalid_partition_linkage_arg",
                "Partition linkage argument indices must be non-negative",
                linkage=linkage,
            )
        if producer_arg_index >= len(partition_args_by_id[producer_partition]) or consumer_arg_index >= len(
            partition_args_by_id[consumer_partition]
        ):
            _raise_partition_rejection(
                "invalid_partition_linkage_arg",
                "Partition linkage references an invalid argument index",
                linkage=linkage,
            )
        producer_wave = partition_to_wave[producer_partition]
        consumer_wave = partition_to_wave[consumer_partition]
        if producer_wave >= consumer_wave:
            _raise_partition_rejection(
                "unordered_partition_linkage",
                (
                    "Partition linkage requires the producer wave to complete before "
                    "the consumer wave"
                ),
                linkage=linkage,
                producer_wave=producer_wave,
                consumer_wave=consumer_wave,
            )
        producer_tensor = partition_args_by_id[producer_partition][producer_arg_index]
        consumer_tensor = partition_args_by_id[consumer_partition][consumer_arg_index]
        if not isinstance(producer_tensor, torch.Tensor) or not isinstance(consumer_tensor, torch.Tensor):
            _raise_partition_rejection(
                "partition_linkage_tensor_only",
                "Partition linkage currently supports tensor arguments only",
                linkage=linkage,
            )
        if producer_tensor.shape != consumer_tensor.shape:
            _raise_partition_rejection(
                "partition_linkage_shape_mismatch",
                (
                    f"Partition linkage shape mismatch: producer {producer_tensor.shape} "
                    f"vs consumer {consumer_tensor.shape}"
                ),
                linkage=linkage,
                producer_shape=list(producer_tensor.shape),
                consumer_shape=list(consumer_tensor.shape),
            )


def _apply_partition_linkages(partition_args_by_id, linkages, completed_partitions, current_wave):
    for linkage in linkages:
        producer_partition = int(linkage["producer_partition"])
        consumer_partition = int(linkage["consumer_partition"])
        if producer_partition not in completed_partitions or consumer_partition not in current_wave:
            continue
        producer_arg_index = int(linkage["producer_arg_index"])
        consumer_arg_index = int(linkage["consumer_arg_index"])
        producer_tensor = partition_args_by_id[producer_partition][producer_arg_index]
        consumer_tensor = partition_args_by_id[consumer_partition][consumer_arg_index]
        with torch.no_grad():
            consumer_tensor.copy_(producer_tensor)


def _generate_riscv_explicit_hivm_guest_src(signature_items, kernel_name: str, packed_metadata) -> str:
    def _c_scalar_type(ty: str) -> str:
        return {
            "i1": "int",
            "i8": "signed char",
            "i16": "short",
            "i32": "int",
            "i64": "long long",
            "u32": "unsigned int",
            "u64": "unsigned long long",
            "fp16": "unsigned short",
            "bf16": "unsigned short",
            "fp32": "float",
            "f32": "float",
            "fp64": "double",
        }[ty]

    def _pointer_element_bytes(ty: str) -> int:
        return {
            "i8": 1,
            "fp16": 2,
            "bf16": 2,
            "fp32": 4,
            "f32": 4,
            "fp64": 8,
        }[ty[1:]]

    guest_trace_enabled = _env_flag_enabled("TRITON_QEMU_GUEST_TRACE")
    explicit_abi_args = packed_metadata.get("qemu_explicit_abi_args", [])
    if not explicit_abi_args:
        raise RuntimeError("Missing explicit HIVM ABI metadata for RISCV guest launcher")

    pointer_arg_ordinals = {}
    total_pointer_args = 0
    for arg_index, (_, ty) in enumerate(signature_items):
        if ty.startswith("*"):
            pointer_arg_ordinals[arg_index] = total_pointer_args
            total_pointer_args += 1

    extern_args: List[str] = []
    setup_lines: List[str] = []
    call_args: List[str] = []
    save_lines: List[str] = []
    pointer_specs = {}
    scalar_vars = {}
    hidden_memref_index = 0
    launch_arg_names = [
        "grid_x",
        "grid_y",
        "grid_z",
        "program_id_x",
        "program_id_y",
        "program_id_z",
    ]
    launch_arg_index = 0

    def _ensure_pointer_spec(arg_index: int):
        if arg_index in pointer_specs:
            return pointer_specs[arg_index]
        _, ty = signature_items[arg_index]
        if not ty.startswith("*"):
            raise RuntimeError(
                f"Explicit HIVM launcher expected pointer signature item for arg {arg_index}, got {ty}"
            )
        ordinal = pointer_arg_ordinals[arg_index]
        argv_index = 5 + ordinal
        var_name = f"arg{arg_index}"
        elem_bytes = _pointer_element_bytes(ty)
        setup_lines.append(
            f"  void *{var_name} = load_arg_buffer(argv[{argv_index}], metas[{arg_index}].size_bytes);"
        )
        setup_lines.append(
            f"  if (metas[{arg_index}].size_bytes % {elem_bytes} != 0) sys_exit(8);"
        )
        setup_lines.append(
            f"  s64 {var_name}_elements = (s64)(metas[{arg_index}].size_bytes / {elem_bytes});"
        )
        setup_lines.append(
            f"  if (metas[{arg_index}].size_bytes != 0) active_tensor_count++;"
        )
        save_lines.append(
            f"  save_arg_buffer(argv[{argv_index}], {var_name}, metas[{arg_index}].size_bytes);"
        )
        pointer_specs[arg_index] = {
            "arg_index": arg_index,
            "var_name": var_name,
        }
        return pointer_specs[arg_index]

    def _ensure_scalar_var(arg_index: int, ty: str) -> str:
        existing = scalar_vars.get(arg_index)
        if existing is not None:
            return existing
        c_type = _c_scalar_type(ty)
        var_name = f"arg{arg_index}"
        if ty in ("fp32", "f32"):
            setup_lines.append(
                f"  union {{ unsigned int u; float f; }} {var_name}_bits; {var_name}_bits.u = (unsigned int)metas[{arg_index}].value_bits; float {var_name} = {var_name}_bits.f;"
            )
        elif ty == "fp64":
            setup_lines.append(
                f"  union {{ unsigned long long u; double f; }} {var_name}_bits; {var_name}_bits.u = metas[{arg_index}].value_bits; double {var_name} = {var_name}_bits.f;"
            )
        elif ty in ("fp16", "bf16"):
            setup_lines.append(
                f"  unsigned short {var_name} = (unsigned short)metas[{arg_index}].value_bits;"
            )
        else:
            setup_lines.append(
                f"  {c_type} {var_name} = ({c_type})metas[{arg_index}].value_bits;"
            )
        scalar_vars[arg_index] = var_name
        return var_name

    for slot in explicit_abi_args:
        kind = slot["kind"]
        if kind == "special":
            extern_args.append(f"{_c_scalar_type(slot['type'])} ffts_base_address")
            call_args.append("0")
            continue
        if kind == "hidden_memref":
            tag = slot.get("tag", f"hidden{hidden_memref_index}")
            hidden_memref_index += 1
            extern_args.extend(
                [
                    f"void *{tag}_base",
                    f"void *{tag}_data",
                    f"s64 {tag}_offset",
                    f"s64 {tag}_size",
                    f"s64 {tag}_stride",
                ]
            )
            call_args.extend(["(void *)0", "(void *)0", "0", "0", "1"])
            continue
        if kind == "visible_memref":
            arg_index = int(slot["arg_index"])
            spec = _ensure_pointer_spec(arg_index)
            extern_args.extend(
                [
                    f"void *{spec['var_name']}_base",
                    f"void *{spec['var_name']}_data",
                    f"s64 {spec['var_name']}_offset",
                    f"s64 {spec['var_name']}_size",
                    f"s64 {spec['var_name']}_stride",
                ]
            )
            call_args.extend(
                [
                    spec["var_name"],
                    spec["var_name"],
                    "0",
                    f"{spec['var_name']}_elements",
                    "1",
                ]
            )
            continue
        if kind == "user_scalar":
            arg_index = int(slot["arg_index"])
            _, ty = signature_items[arg_index]
            var_name = _ensure_scalar_var(arg_index, ty)
            extern_args.append(f"{_c_scalar_type(ty)} {var_name}")
            call_args.append(var_name)
            continue
        if kind == "launch":
            if launch_arg_index >= len(launch_arg_names):
                raise RuntimeError("Explicit HIVM launcher saw more than 6 launch arguments")
            launch_name = launch_arg_names[launch_arg_index]
            launch_arg_index += 1
            extern_args.append(f"unsigned int {launch_name}")
            call_args.append(launch_name)
            continue
        raise RuntimeError(f"Unknown explicit HIVM ABI slot kind: {kind}")

    if launch_arg_index not in (3, 6):
        raise RuntimeError(
            f"Explicit HIVM launcher saw an unsupported launch argument count: {launch_arg_index}"
        )

    if launch_arg_index == 3:
        kernel_call = f"  {kernel_name}({', '.join(call_args)});"
    else:
        trace_program_id_before = ""
        trace_program_id_after = ""
        if guest_trace_enabled:
            trace_program_id_before = """        trace_literal("TRACE program-id=");
        trace_u64((ulong)program_id_x);
        trace_literal(",");
        trace_u64((ulong)program_id_y);
        trace_literal(",");
        trace_u64((ulong)program_id_z);
        trace_literal("\\n");
"""
            trace_program_id_after = """        trace_literal("TRACE program-done=");
        trace_u64((ulong)program_id_x);
        trace_literal(",");
        trace_u64((ulong)program_id_y);
        trace_literal(",");
        trace_u64((ulong)program_id_z);
        trace_literal("\\n");
"""
        kernel_call = f"""  for (unsigned int program_id_z = 0; program_id_z < grid_z; ++program_id_z) {{
    for (unsigned int program_id_y = 0; program_id_y < grid_y; ++program_id_y) {{
      for (unsigned int program_id_x = 0; program_id_x < grid_x; ++program_id_x) {{
{trace_program_id_before}        {kernel_name}({", ".join(call_args)});
{trace_program_id_after}      }}
    }}
  }}"""

    trace_helpers = ""
    trace_after_argc = ""
    trace_after_open = ""
    trace_after_read = ""
    trace_after_grid = ""
    trace_after_tensor_setup = ""
    trace_after_tls_setup = ""
    trace_before_call = ""
    trace_after_call = ""
    trace_malloc_block = ""
    trace_malloc_result_block = ""
    trace_malloc_caller_block = ""
    trace_malloc_rewrite_block = ""
    trace_dealloc_handoff_block = ""
    trace_next_head_extend_block = """int traceExpectNextHeadExtend = 0;
int traceExpectNextHeadPostBypassExtend = 0;
int traceEnableNextHeadStoreBypass = 0;
int traceNextHeadStoreBypassIndex = 0;
ulong traceNextHeadPostBypassResumeRa = 0;

__attribute__((used, noinline)) void __triton_trace_next_head_extendhfsf2(
    ulong callerRa, ulong liveFp, ulong liveS11, ulong liveS2, ulong liveS6, ulong liveS7, ulong liveT0, ulong liveS4) {
  (void)callerRa;
  (void)liveFp;
  (void)liveS11;
  (void)liveS2;
  (void)liveS6;
  (void)liveS7;
  (void)liveT0;
  (void)liveS4;
}

__attribute__((used, noinline)) void __triton_trace_next_head_post_bypass_extendhfsf2(
    ulong callerRa, ulong liveFp, ulong liveS11, ulong liveS2, ulong liveS6, ulong liveS7, ulong liveT0, ulong liveS4) {
  (void)callerRa;
  (void)liveFp;
  (void)liveS11;
  (void)liveS2;
  (void)liveS6;
  (void)liveS7;
  (void)liveT0;
  (void)liveS4;
}

__attribute__((used, noinline)) void __triton_trace_next_head_store_rewrite_pre(
    ulong callerRa, ulong resumeRa, ulong liveFp, ulong liveSp, ulong liveS4, ulong liveS9, ulong altBase) {
  (void)callerRa;
  (void)resumeRa;
  (void)liveFp;
  (void)liveSp;
  (void)liveS4;
  (void)liveS9;
  (void)altBase;
}

__attribute__((used, noinline)) void __triton_trace_next_head_store_rewrite_post(
    ulong callerRa, ulong resumeRa, ulong liveFp, ulong preSp, ulong postSp, ulong postS4, ulong postS9,
    ulong altBase) {
  (void)callerRa;
  (void)resumeRa;
  (void)liveFp;
  (void)preSp;
  (void)postSp;
  (void)postS4;
  (void)postS9;
  (void)altBase;
}

__attribute__((used, noinline)) ulong __triton_maybe_bypass_next_head_extend_store(
    ulong callerRa, ulong liveFp, ulong bits) {
  (void)callerRa;
  (void)liveFp;
  (void)bits;
  return 0;
}
"""
    memref_trace_block = ""
    memref_trace_ptr_block = ""
    memref_trace_first_copy_block = ""
    memref_trace_repair_block = ""
    memref_trace_span_block = ""
    if guest_trace_enabled:
        trace_helpers = """static ulong trace_cstr_len(const char *text) {
  ulong len = 0;
  while (text[len] != 0)
    len++;
  return len;
}

static void trace_literal(const char *text) {
  sys_write(2, text, trace_cstr_len(text));
}

static void trace_u64(ulong value) {
  char buf[32];
  int len = 0;
  if (value == 0) {
    buf[len++] = '0';
  } else {
    while (value != 0) {
      buf[len++] = (char)('0' + (value % 10));
      value /= 10;
    }
    for (int left = 0, right = len - 1; left < right; ++left, --right) {
      char tmp = buf[left];
      buf[left] = buf[right];
      buf[right] = tmp;
    }
  }
  sys_write(2, buf, (ulong)len);
}

static void trace_s64(s64 value) {
  if (value < 0) {
    char minus = '-';
    sys_write(2, &minus, 1);
    trace_u64((ulong)(-value));
    return;
  }
  trace_u64((ulong)value);
}

static void trace_hex_u64(ulong value) {
  static const char hex_digits[] = "0123456789abcdef";
  char buf[2 + (sizeof(ulong) * 2)];
  int started = 0;
  int len = 0;
  buf[len++] = '0';
  buf[len++] = 'x';
  for (int shift = (int)(sizeof(ulong) * 8) - 4; shift >= 0; shift -= 4) {
    unsigned int digit = (unsigned int)((value >> shift) & 0xfu);
    if (!started && digit == 0 && shift != 0)
      continue;
    started = 1;
    buf[len++] = hex_digits[digit];
  }
  if (!started)
    buf[len++] = '0';
  sys_write(2, buf, (ulong)len);
}

static ulong trace_read_sp(void) {
  ulong value = 0;
  asm volatile("mv %0, sp" : "=r"(value));
  return value;
}

static ulong trace_read_fp(void) {
  ulong value = 0;
  asm volatile("mv %0, s0" : "=r"(value));
  return value;
}

static ulong trace_read_ra(void) {
  ulong value = 0;
  asm volatile("mv %0, ra" : "=r"(value));
  return value;
}

static void trace_qword_window(const char *label, const ulong *base, s64 wordCount) {
  trace_literal(label);
  trace_literal(" base=");
  trace_hex_u64((ulong)base);
  trace_literal("\\n");
  for (s64 index = 0; index < wordCount; ++index) {
    trace_literal(label);
    trace_literal(" slot=");
    trace_s64(index);
    trace_literal(" addr=");
    trace_hex_u64((ulong)(base + index));
    trace_literal(" value=");
    trace_hex_u64(base[index]);
    trace_literal("\\n");
  }
}

static void trace_byte_window(const char *label, const unsigned char *base, s64 byteCount) {
  trace_literal(label);
  trace_literal(" base=");
  trace_hex_u64((ulong)base);
  trace_literal("\\n");
  for (s64 index = 0; index < byteCount; ++index) {
    trace_literal(label);
    trace_literal(" byte=");
    trace_s64(index);
    trace_literal(" addr=");
    trace_hex_u64((ulong)(base + index));
    trace_literal(" value=");
    trace_u64((ulong)base[index]);
    trace_literal("\\n");
  }
}
"""
        trace_after_argc = """  trace_literal("TRACE argc=");
  trace_u64(argc);
  trace_literal("\\n");
"""
        trace_after_open = """  trace_literal("TRACE meta-fd=");
  trace_s64(fd);
  trace_literal("\\n");
"""
        trace_after_read = """  trace_literal("TRACE meta-read=");
  trace_s64(meta_read);
  trace_literal("\\n");
"""
        trace_after_grid = """  trace_literal("TRACE grid=");
  trace_u64((ulong)grid_x);
  trace_literal(",");
  trace_u64((ulong)grid_y);
  trace_literal(",");
  trace_u64((ulong)grid_z);
  trace_literal("\\n");
"""
        trace_after_tensor_setup = """  trace_literal("TRACE active-tensors=");
  trace_u64((ulong)active_tensor_count);
  trace_literal("\\n");
"""
        trace_after_tls_setup = """  trace_literal("TRACE fake-tls-base=");
  trace_u64((ulong)tlsBuf);
  trace_literal(" size=");
  trace_u64((ulong)262144);
  trace_literal("\\n");
  trace_literal("TRACE fake-tp=");
  trace_u64(fakeTp);
  trace_literal("\\n");
"""
        trace_before_call = """  trace_literal("TRACE before-kernel\\n");
"""
        trace_after_call = """  trace_literal("TRACE after-kernel\\n");
"""
        trace_malloc_block = """  trace_literal("TRACE malloc size=");
  trace_u64(size);
  trace_literal("\\n");
"""
        trace_malloc_result_block = """  trace_literal("TRACE malloc ptr=");
  trace_u64((ulong)buf);
  trace_literal(" size=");
  trace_u64(size);
  trace_literal("\\n");
"""
        trace_malloc_caller_block = """  trace_literal("TRACE malloc caller-ra=");
  trace_hex_u64(callerRa);
  trace_literal(" caller-fp=");
  trace_hex_u64((ulong)callerFrame);
  trace_literal(" caller-sp=");
  trace_hex_u64((ulong)callerSp);
  trace_literal("\\n");
  if (size == 65600ul || size == 32ul || size == 4ul || size == 0ul) {
    trace_qword_window("TRACE malloc caller-sp", (const ulong *)callerSp, 8);
    if (callerFrame != (char *)0)
      trace_qword_window("TRACE malloc caller-fp", (const ulong *)(callerFrame - 64), 8);
  }
"""
        trace_malloc_rewrite_block = """    trace_literal("TRACE malloc rewrite caller=");
    trace_u64(callerRa);
    trace_literal(" resume=");
    trace_u64(*rewrittenRa);
    trace_literal("\\n");
"""
        trace_dealloc_handoff_block = """  static ulong traceDeallocClusterStep = 0;
  static int traceExpectDeallocPost = 0;
  static int traceTrackLaterNextHead = 0;
  static ulong traceLaterNextHeadStep = 0;
  int justArmedLaterNextHead = 0;
  ulong liveS1 = 0;
  ulong liveS3 = 0;
  ulong liveS4 = 0;
  ulong liveS6 = 0;
  ulong liveS7 = 0;
  asm volatile("mv %0, s1" : "=r"(liveS1));
  asm volatile("mv %0, s3" : "=r"(liveS3));
  asm volatile("mv %0, s4" : "=r"(liveS4));
  asm volatile("mv %0, s6" : "=r"(liveS6));
  asm volatile("mv %0, s7" : "=r"(liveS7));
  if (size == 65600ul && callerRa == 0x15daaul) {
    traceExpectNextHeadExtend = 1;
    traceEnableNextHeadStoreBypass = 1;
    traceNextHeadStoreBypassIndex = 0;
    traceNextHeadMallocCallerRa = callerRa;
    traceNextHeadMallocCallerFp = (ulong)callerFrame;
    traceNextHeadMallocCallerSp = (ulong)callerSp;
    trace_literal("TRACE next-head-direct-arm caller-ra=");
    trace_hex_u64(callerRa);
    trace_literal(" caller-fp=");
    trace_hex_u64((ulong)callerFrame);
    trace_literal(" caller-sp=");
    trace_hex_u64((ulong)callerSp);
    trace_literal("\\n");
    if (callerFrame != (char *)0) {
      trace_qword_window("TRACE next-head-direct-arm frame", (const ulong *)(callerFrame - 0x150), 16);
      trace_byte_window("TRACE next-head-direct-arm scratch", (const unsigned char *)(callerFrame - 0xc8), 16);
    }
  }
  if (traceExpectDeallocPost && size == 65600ul) {
    char *liveBase = (char *)0;
    ulong liveSize = 0;
    ulong liveOffset = 0;
    traceExpectDeallocPost = 0;
    trace_literal("TRACE dealloc-post caller-ra=");
    trace_hex_u64(callerRa);
    trace_literal(" s1=");
    trace_hex_u64(liveS1);
    trace_literal(" s3=");
    trace_hex_u64(liveS3);
    trace_literal(" s4=");
    trace_hex_u64(liveS4);
    trace_literal(" s6=");
    trace_hex_u64(liveS6);
    trace_literal(" s7=");
    trace_hex_u64(liveS7);
    trace_literal("\\n");
    if (liveS4 != 0 && lookup_allocation((void *)liveS4, &liveBase, &liveSize, &liveOffset) &&
        liveOffset + 4ul * sizeof(ulong) <= liveSize)
      trace_qword_window("TRACE dealloc-post ptrs", (const ulong *)liveS4, 4);
    else {
      trace_literal("TRACE dealloc-post ptrs-untracked=");
      trace_hex_u64(liveS4);
      trace_literal("\\n");
    }
    if (liveS6 != 0 && lookup_allocation((void *)liveS6, &liveBase, &liveSize, &liveOffset) &&
        liveOffset + 4ul <= liveSize)
      trace_byte_window("TRACE dealloc-post flags-in", (const unsigned char *)liveS6, 4);
    else {
      trace_literal("TRACE dealloc-post flags-in-untracked=");
      trace_hex_u64(liveS6);
      trace_literal("\\n");
    }
    if (liveS1 != 0 && lookup_allocation((void *)liveS1, &liveBase, &liveSize, &liveOffset) &&
        liveOffset + 4ul <= liveSize)
      trace_byte_window("TRACE dealloc-post flags-out", (const unsigned char *)liveS1, 4);
    else {
      trace_literal("TRACE dealloc-post flags-out-untracked=");
      trace_hex_u64(liveS1);
      trace_literal("\\n");
    }
    traceTrackLaterNextHead = 1;
    traceLaterNextHeadStep = 0;
    justArmedLaterNextHead = 1;
  }
  if (traceTrackLaterNextHead && !justArmedLaterNextHead) {
    ulong expectedSize = 0;
    if (traceLaterNextHeadStep == 0 || traceLaterNextHeadStep == 1)
      expectedSize = 32832ul;
    else if (traceLaterNextHeadStep == 2 || traceLaterNextHeadStep == 3 ||
             traceLaterNextHeadStep == 5 || traceLaterNextHeadStep == 6)
      expectedSize = 576ul;
    else if (traceLaterNextHeadStep == 4 || traceLaterNextHeadStep == 7)
      expectedSize = 16384ul;
    else if (traceLaterNextHeadStep == 8)
      expectedSize = 65600ul;
    if (size == expectedSize) {
      traceLaterNextHeadStep += 1;
      if (traceLaterNextHeadStep == 9) {
        traceExpectNextHeadExtend = 1;
        traceEnableNextHeadStoreBypass = 1;
        traceNextHeadStoreBypassIndex = 0;
        traceNextHeadMallocCallerRa = callerRa;
        traceNextHeadMallocCallerFp = (ulong)callerFrame;
        traceNextHeadMallocCallerSp = (ulong)callerSp;
        if (callerFrame != (char *)0) {
          trace_literal("TRACE next-head-malloc-rewrite slots-pre -0x108=");
          trace_hex_u64(*(const ulong *)(callerFrame - 0x108));
          trace_literal(" -0xf0=");
          trace_hex_u64(*(const ulong *)(callerFrame - 0xf0));
          trace_literal("\\n");
          *(ulong *)(callerFrame - 0x108) = 0;
          *(ulong *)(callerFrame - 0xf0) = 0;
          trace_literal("TRACE next-head-malloc-rewrite slots-post -0x108=");
          trace_hex_u64(*(const ulong *)(callerFrame - 0x108));
          trace_literal(" -0xf0=");
          trace_hex_u64(*(const ulong *)(callerFrame - 0xf0));
          trace_literal("\\n");
          trace_qword_window("TRACE next-head-malloc-rewrite frame", (const ulong *)(callerFrame - 0x150), 16);
          trace_byte_window("TRACE next-head-malloc-rewrite scratch", (const unsigned char *)(callerFrame - 0xc8), 16);
        }
        rewrittenLaterNextHeadRa = callerRa + 8ul;
        trace_literal("TRACE next-head-malloc-rewrite caller-ra=");
        trace_hex_u64(callerRa);
        trace_literal(" resume-ra=");
        trace_hex_u64(rewrittenLaterNextHeadRa);
        trace_literal("\\n");
        traceTrackLaterNextHead = 0;
        traceLaterNextHeadStep = 0;
      }
    } else if (size == 32832ul) {
      traceLaterNextHeadStep = 1;
    } else {
      traceTrackLaterNextHead = 0;
      traceLaterNextHeadStep = 0;
    }
  }
  if (size == 32ul && traceDeallocClusterStep == 0) {
    traceDeallocClusterStep = 1;
  } else if (size == 4ul && (traceDeallocClusterStep == 1 || traceDeallocClusterStep == 3)) {
    traceDeallocClusterStep += 1;
  } else if (size == 0ul && (traceDeallocClusterStep == 2 || traceDeallocClusterStep == 4)) {
    traceDeallocClusterStep += 1;
  } else if (size == 32ul) {
    traceDeallocClusterStep = 1;
  } else {
    traceDeallocClusterStep = 0;
    traceExpectDeallocPost = 0;
  }
  if (traceDeallocClusterStep == 5) {
    char *liveBase = (char *)0;
    ulong liveSize = 0;
    ulong liveOffset = 0;
    traceDeallocClusterStep = 0;
    traceExpectDeallocPost = 1;
    trace_literal("TRACE dealloc-pre caller-ra=");
    trace_hex_u64(callerRa);
    trace_literal(" s1=");
    trace_hex_u64(liveS1);
    trace_literal(" s3=");
    trace_hex_u64(liveS3);
    trace_literal(" s4=");
    trace_hex_u64(liveS4);
    trace_literal(" s6=");
    trace_hex_u64(liveS6);
    trace_literal(" s7=");
    trace_hex_u64(liveS7);
    trace_literal("\\n");
    trace_literal("TRACE dealloc-pre s1=");
    trace_hex_u64(liveS1);
    trace_literal(" s3=");
    trace_hex_u64(liveS3);
    trace_literal(" s4=");
    trace_hex_u64(liveS4);
    trace_literal(" s6=");
    trace_hex_u64(liveS6);
    trace_literal(" s7=");
    trace_hex_u64(liveS7);
    trace_literal("\\n");
    if (liveS4 != 0 && lookup_allocation((void *)liveS4, &liveBase, &liveSize, &liveOffset) &&
        liveOffset + 4ul * sizeof(ulong) <= liveSize)
      trace_qword_window("TRACE dealloc-pre ptrs", (const ulong *)liveS4, 4);
    else {
      trace_literal("TRACE dealloc-pre ptrs-untracked=");
      trace_hex_u64(liveS4);
      trace_literal("\\n");
    }
    if (liveS6 != 0 && lookup_allocation((void *)liveS6, &liveBase, &liveSize, &liveOffset) &&
        liveOffset + 4ul <= liveSize)
      trace_byte_window("TRACE dealloc-pre flags-in", (const unsigned char *)liveS6, 4);
    else {
      trace_literal("TRACE dealloc-pre flags-in-untracked=");
      trace_hex_u64(liveS6);
      trace_literal("\\n");
    }
    if (liveS1 != 0 && lookup_allocation((void *)liveS1, &liveBase, &liveSize, &liveOffset) &&
        liveOffset + 4ul <= liveSize)
      trace_byte_window("TRACE dealloc-pre flags-out", (const unsigned char *)liveS1, 4);
    else {
      trace_literal("TRACE dealloc-pre flags-out-untracked=");
      trace_hex_u64(liveS1);
      trace_literal("\\n");
    }
  }
"""
        trace_next_head_extend_block = """int traceExpectNextHeadExtend = 0;
int traceExpectNextHeadPostBypassExtend = 0;
int traceEnableNextHeadStoreBypass = 0;
int traceNextHeadStoreBypassIndex = 0;
static ulong traceNextHeadMallocCallerRa = 0;
static ulong traceNextHeadMallocCallerFp = 0;
static ulong traceNextHeadMallocCallerSp = 0;
ulong traceNextHeadPostBypassResumeRa = 0;

__attribute__((used, noinline)) void __triton_trace_next_head_extendhfsf2(
    ulong callerRa, ulong liveFp, ulong liveS11, ulong liveS2, ulong liveS6, ulong liveS7, ulong liveT0, ulong liveS4) {
  char *allocBase = (char *)0;
  ulong allocSize = 0;
  ulong allocOffset = 0;
  ulong frameMinus150 = 0;
  ulong frameMinus108 = 0;
  ulong frameMinusF8 = 0;
  ulong frameMinusF0 = 0;
  ulong frameMinusE0 = 0;
  if (!traceExpectNextHeadExtend)
    return;
  traceExpectNextHeadExtend = 0;
  trace_literal("TRACE next-head-extend armed-by-malloc-ra=");
  trace_hex_u64(traceNextHeadMallocCallerRa);
  trace_literal(" armed-fp=");
  trace_hex_u64(traceNextHeadMallocCallerFp);
  trace_literal(" armed-sp=");
  trace_hex_u64(traceNextHeadMallocCallerSp);
  trace_literal(" caller-ra=");
  trace_hex_u64(callerRa);
  trace_literal(" live-fp=");
  trace_hex_u64(liveFp);
  trace_literal(" s11=");
  trace_hex_u64(liveS11);
  trace_literal(" s2=");
  trace_hex_u64(liveS2);
  trace_literal(" s6=");
  trace_hex_u64(liveS6);
  trace_literal(" s7=");
  trace_hex_u64(liveS7);
  trace_literal(" t0=");
  trace_hex_u64(liveT0);
  trace_literal(" s4=");
  trace_hex_u64(liveS4);
  trace_literal("\\n");
  if (liveFp == 0) {
    trace_literal("TRACE next-head-extend missing-fp\\n");
    return;
  }
  frameMinus150 = *(const ulong *)(liveFp - 0x150);
  frameMinus108 = *(const ulong *)(liveFp - 0x108);
  frameMinusF8 = *(const ulong *)(liveFp - 0xf8);
  frameMinusF0 = *(const ulong *)(liveFp - 0xf0);
  frameMinusE0 = *(const ulong *)(liveFp - 0xe0);
  trace_literal("TRACE next-head-extend slots -0x150=");
  trace_hex_u64(frameMinus150);
  trace_literal(" -0x108=");
  trace_hex_u64(frameMinus108);
  trace_literal(" -0xf8=");
  trace_hex_u64(frameMinusF8);
  trace_literal(" -0xf0=");
  trace_hex_u64(frameMinusF0);
  trace_literal(" -0xe0=");
  trace_hex_u64(frameMinusE0);
  trace_literal("\\n");
  trace_qword_window("TRACE next-head-extend frame", (const ulong *)(liveFp - 0x150), 16);
  trace_byte_window("TRACE next-head-extend scratch", (const unsigned char *)(liveFp - 0xc8), 16);
  if (frameMinus150 != 0 && lookup_allocation((void *)frameMinus150, &allocBase, &allocSize, &allocOffset)) {
    trace_literal("TRACE next-head-extend malloc-buf base=");
    trace_hex_u64((ulong)allocBase);
    trace_literal(" size=");
    trace_u64(allocSize);
    trace_literal(" offset=");
    trace_u64(allocOffset);
    trace_literal("\\n");
  } else {
    trace_literal("TRACE next-head-extend malloc-buf-untracked=");
    trace_hex_u64(frameMinus150);
    trace_literal("\\n");
  }
  if (liveS11 != 0 && lookup_allocation((void *)liveS11, &allocBase, &allocSize, &allocOffset)) {
    trace_literal("TRACE next-head-extend aligned-buf base=");
    trace_hex_u64((ulong)allocBase);
    trace_literal(" size=");
    trace_u64(allocSize);
    trace_literal(" offset=");
    trace_u64(allocOffset);
    trace_literal("\\n");
  } else {
    trace_literal("TRACE next-head-extend aligned-buf-untracked=");
    trace_hex_u64(liveS11);
    trace_literal("\\n");
  }
  if (liveS4 != 0 && lookup_allocation((void *)liveS4, &allocBase, &allocSize, &allocOffset)) {
    trace_literal("TRACE next-head-extend out-buf base=");
    trace_hex_u64((ulong)allocBase);
    trace_literal(" size=");
    trace_u64(allocSize);
    trace_literal(" offset=");
    trace_u64(allocOffset);
    trace_literal("\\n");
  } else {
    trace_literal("TRACE next-head-extend out-buf-untracked=");
    trace_hex_u64(liveS4);
    trace_literal("\\n");
  }
}

__attribute__((used, noinline)) void __triton_trace_next_head_post_bypass_extendhfsf2(
    ulong callerRa, ulong liveFp, ulong liveS11, ulong liveS2, ulong liveS6, ulong liveS7, ulong liveT0, ulong liveS4) {
  char *allocBase = (char *)0;
  ulong allocSize = 0;
  ulong allocOffset = 0;
  ulong slotBC = 0;
  ulong slotB4 = 0;
  ulong slotAC = 0;
  ulong slotA4 = 0;
  if (!traceExpectNextHeadPostBypassExtend)
    return;
  traceExpectNextHeadPostBypassExtend = 0;
  trace_literal("TRACE next-head-post-bypass-extend resume-ra=");
  trace_hex_u64(traceNextHeadPostBypassResumeRa);
  trace_literal(" caller-ra=");
  trace_hex_u64(callerRa);
  trace_literal(" live-fp=");
  trace_hex_u64(liveFp);
  trace_literal(" s11=");
  trace_hex_u64(liveS11);
  trace_literal(" s2=");
  trace_hex_u64(liveS2);
  trace_literal(" s6=");
  trace_hex_u64(liveS6);
  trace_literal(" s7=");
  trace_hex_u64(liveS7);
  trace_literal(" t0=");
  trace_hex_u64(liveT0);
  trace_literal(" s4=");
  trace_hex_u64(liveS4);
  trace_literal("\\n");
  if (liveFp == 0) {
    trace_literal("TRACE next-head-post-bypass missing-fp\\n");
    return;
  }
  slotBC = *(const unsigned int *)(liveFp - 0xbc);
  slotB4 = *(const unsigned int *)(liveFp - 0xb4);
  slotAC = *(const unsigned int *)(liveFp - 0xac);
  slotA4 = *(const unsigned int *)(liveFp - 0xa4);
  trace_literal("TRACE next-head-post-bypass slots -0xbc=");
  trace_hex_u64(slotBC);
  trace_literal(" -0xb4=");
  trace_hex_u64(slotB4);
  trace_literal(" -0xac=");
  trace_hex_u64(slotAC);
  trace_literal(" -0xa4=");
  trace_hex_u64(slotA4);
  trace_literal("\\n");
  trace_byte_window("TRACE next-head-post-bypass frame", (const unsigned char *)(liveFp - 0xc0), 32);
  if (liveS11 != 0 && lookup_allocation((void *)liveS11, &allocBase, &allocSize, &allocOffset)) {
    trace_literal("TRACE next-head-post-bypass aligned-buf base=");
    trace_hex_u64((ulong)allocBase);
    trace_literal(" size=");
    trace_u64(allocSize);
    trace_literal(" offset=");
    trace_u64(allocOffset);
    trace_literal("\\n");
  } else {
    trace_literal("TRACE next-head-post-bypass aligned-buf-untracked=");
    trace_hex_u64(liveS11);
    trace_literal("\\n");
  }
  if (liveS4 != 0 && lookup_allocation((void *)liveS4, &allocBase, &allocSize, &allocOffset)) {
    trace_literal("TRACE next-head-post-bypass out-buf base=");
    trace_hex_u64((ulong)allocBase);
    trace_literal(" size=");
    trace_u64(allocSize);
    trace_literal(" offset=");
    trace_u64(allocOffset);
    trace_literal("\\n");
  } else {
    trace_literal("TRACE next-head-post-bypass out-buf-untracked=");
    trace_hex_u64(liveS4);
    trace_literal("\\n");
  }
}

__attribute__((used, noinline)) void __triton_trace_next_head_store_rewrite_pre(
    ulong callerRa, ulong resumeRa, ulong liveFp, ulong liveSp, ulong liveS4, ulong liveS9, ulong altBase) {
  trace_literal("TRACE next-head-store-rewrite-pre caller-ra=");
  trace_hex_u64(callerRa);
  trace_literal(" resume-ra=");
  trace_hex_u64(resumeRa);
  trace_literal(" live-fp=");
  trace_hex_u64(liveFp);
  trace_literal(" live-sp=");
  trace_hex_u64(liveSp);
  trace_literal(" s4=");
  trace_hex_u64(liveS4);
  trace_literal(" s9=");
  trace_hex_u64(liveS9);
  trace_literal(" alt-base=");
  trace_hex_u64(altBase);
  trace_literal("\\n");
  if (liveFp != 0) {
    trace_qword_window("TRACE next-head-store-rewrite-pre frame", (const ulong *)(liveFp - 0xc0), 8);
    trace_byte_window("TRACE next-head-store-rewrite-pre scratch", (const unsigned char *)(liveFp - 0xc8), 16);
  }
}

__attribute__((used, noinline)) void __triton_trace_next_head_store_rewrite_post(
    ulong callerRa, ulong resumeRa, ulong liveFp, ulong preSp, ulong postSp, ulong postS4, ulong postS9,
    ulong altBase) {
  trace_literal("TRACE next-head-store-rewrite-post caller-ra=");
  trace_hex_u64(callerRa);
  trace_literal(" resume-ra=");
  trace_hex_u64(resumeRa);
  trace_literal(" live-fp=");
  trace_hex_u64(liveFp);
  trace_literal(" pre-sp=");
  trace_hex_u64(preSp);
  trace_literal(" post-sp=");
  trace_hex_u64(postSp);
  trace_literal(" post-s4=");
  trace_hex_u64(postS4);
  trace_literal(" post-s9=");
  trace_hex_u64(postS9);
  trace_literal(" alt-base=");
  trace_hex_u64(altBase);
  trace_literal("\\n");
  if (liveFp != 0) {
    trace_qword_window("TRACE next-head-store-rewrite-post frame", (const ulong *)(liveFp - 0xc0), 8);
    trace_byte_window("TRACE next-head-store-rewrite-post scratch", (const unsigned char *)(liveFp - 0xc8), 16);
  }
}

__attribute__((used, noinline)) ulong __triton_maybe_bypass_next_head_extend_store(
    ulong callerRa, ulong liveFp, ulong bits) {
  int idx = 0;
  s64 slotOffset = 0;
  ulong resumeRa = 0;
  if (!traceEnableNextHeadStoreBypass || liveFp == 0)
    return 0;
  idx = traceNextHeadStoreBypassIndex;
  if (idx >= 8) {
    traceEnableNextHeadStoreBypass = 0;
    return 0;
  }
  traceNextHeadStoreBypassIndex = idx + 1;
  switch (idx) {
  case 0:
    slotOffset = -0xc0;
    break;
  case 1:
    slotOffset = -0xb8;
    break;
  case 2:
    slotOffset = -0xb0;
    break;
  case 3:
    slotOffset = -0xa8;
    break;
  case 4:
    slotOffset = -0xbc;
    break;
  case 5:
    slotOffset = -0xb4;
    break;
  case 6:
    slotOffset = -0xac;
    break;
  default:
    slotOffset = -0xa4;
    break;
  }
  resumeRa = callerRa + 4ul;
  if (idx == 3) {
    traceExpectNextHeadPostBypassExtend = 1;
    traceNextHeadPostBypassResumeRa = resumeRa;
  }
  if (idx == 7)
    traceEnableNextHeadStoreBypass = 0;
  *(unsigned int *)((char *)liveFp + slotOffset) = (unsigned int)bits;
  return resumeRa;
}
"""
        memref_trace_block = """  ulong memrefCallerRa = 0;
  ulong memrefCallerSp = 0;
  ulong memrefCallerFp = 0;
  asm volatile("mv %0, ra" : "=r"(memrefCallerRa));
  asm volatile("mv %0, sp" : "=r"(memrefCallerSp));
  asm volatile("mv %0, s0" : "=r"(memrefCallerFp));
  trace_literal("TRACE memrefCopy caller-ra=");
  trace_hex_u64(memrefCallerRa);
  trace_literal(" caller-sp=");
  trace_hex_u64(memrefCallerSp);
  trace_literal(" caller-fp=");
  trace_hex_u64(memrefCallerFp);
  trace_literal("\\n");
  trace_literal("TRACE memrefCopy rank=");
  trace_s64(rank);
  trace_literal(" elem=");
  trace_s64(elemSize);
  trace_literal(" srcDesc=");
  trace_hex_u64((ulong)srcArg->descriptor);
  trace_literal(" dstDesc=");
  trace_hex_u64((ulong)dstArg->descriptor);
  trace_literal(" srcBase=");
  trace_u64((ulong)src->base_ptr);
  trace_literal(" srcData=");
  trace_u64((ulong)src->data);
  trace_literal(" dstBase=");
  trace_u64((ulong)dst->base_ptr);
  trace_literal(" dstData=");
  trace_u64((ulong)dst->data);
  trace_literal(" srcOff=");
  trace_s64(src->offset);
  trace_literal(" dstOff=");
  trace_s64(dst->offset);
  trace_literal("\\n");
  for (s64 axis = 0; axis < rank; ++axis) {
    trace_literal("TRACE memrefCopy axis=");
    trace_s64(axis);
    trace_literal(" src=");
    trace_s64(srcSizes[axis]);
    trace_literal("/");
    trace_s64(srcStrides[axis]);
    trace_literal(" dst=");
    trace_s64(dstSizes[axis]);
    trace_literal("/");
    trace_s64(dstStrides[axis]);
    trace_literal("\\n");
  }
  for (s64 slot = 0; slot < 3 + rank * 2; ++slot) {
    trace_literal("TRACE memrefCopy src-raw slot=");
    trace_s64(slot);
    trace_literal(" value=");
    trace_hex_u64(((const ulong *)srcArg->descriptor)[slot]);
    trace_literal(" dst-raw=");
    trace_hex_u64(((const ulong *)dstArg->descriptor)[slot]);
    trace_literal("\\n");
  }
"""
        memref_trace_ptr_block = """  trace_literal("TRACE memrefCopy ptrs srcPtr=");
  trace_u64((ulong)srcPtr);
  trace_literal(" dstPtr=");
  trace_u64((ulong)dstPtr);
  trace_literal("\\n");
"""
        memref_trace_first_copy_block = """    if (readIndex == 0 && writeIndex == 0) {
      trace_literal("TRACE memrefCopy copy0 src=");
      trace_u64((ulong)(srcPtr + readIndex));
      trace_literal(" dst=");
      trace_u64((ulong)(dstPtr + writeIndex));
      trace_literal(" bytes=");
      trace_s64(elemSize);
      if (elemSize >= 2) {
        trace_literal(" src16=");
        trace_u64((ulong)(*(const unsigned short *)(srcPtr + readIndex)));
        trace_literal(" dst16=");
        trace_u64((ulong)(*(const unsigned short *)(dstPtr + writeIndex)));
      } else if (elemSize == 1) {
        trace_literal(" src8=");
        trace_u64((ulong)(*(const unsigned char *)(srcPtr + readIndex)));
        trace_literal(" dst8=");
        trace_u64((ulong)(*(const unsigned char *)(dstPtr + writeIndex)));
      }
      trace_literal("\\n");
    }
"""
        memref_trace_repair_block = """  if (repairDstStrides) {
    trace_literal("TRACE memrefCopy repaired-dst-strides");
    for (s64 axis = 0; axis < rank; ++axis) {
      trace_literal(" axis=");
      trace_s64(axis);
      trace_literal(" dst=");
      trace_s64(dstSizes[axis]);
      trace_literal("/");
      trace_s64(effectiveDstStrides[axis]);
    }
    trace_literal("\\n");
  }
"""
        memref_trace_span_block = """  if (haveDstAllocation) {
    trace_literal("TRACE memrefCopy dst-span allocBase=");
    trace_u64((ulong)dstAllocBase);
    trace_literal(" allocSize=");
    trace_u64(dstAllocSize);
    trace_literal(" allocOffset=");
    trace_u64(dstAllocOffset);
    trace_literal(" required=");
    trace_u64(requiredDstBytes);
    trace_literal("\\n");
  }
"""

    # No-zfh guests link standalone helper sources instead of embedding wrappers
    # into guest_runner.c, which keeps compiler-side and runtime-side linkage aligned.
    soft_fp_half_helpers = ""

    malloc_return_rewrite_block = ""
    for rule in _GUEST_MALLOC_RETURN_REWRITE_RULES:
        malloc_return_rewrite_block += f"""  if (size == {rule["size"]}ul && callerRa == {rule["caller_ra"]}ul) {{
    *(ulong *)(callerFrame + ({rule["raw_slot_offset"]})) = (ulong)buf;
    *(ulong *)(callerFrame + ({rule["aligned_slot_offset"]})) = (((ulong)buf + 63ul) & ~63ul);
    *rewrittenRa = {rule["resume_ra"]}ul;
{trace_malloc_rewrite_block}    return buf;
  }}
"""

    return f"""typedef unsigned long ulong;
typedef unsigned long long u64;
typedef long s64;

struct arg_meta {{
  u64 size_bytes;
  u64 value_bits;
}};

struct allocation_record {{
  char *base;
  ulong size;
}};

static s64 syscall6(s64 n, s64 a0, s64 a1, s64 a2, s64 a3, s64 a4, s64 a5) {{
  register s64 x10 asm("a0") = a0;
  register s64 x11 asm("a1") = a1;
  register s64 x12 asm("a2") = a2;
  register s64 x13 asm("a3") = a3;
  register s64 x14 asm("a4") = a4;
  register s64 x15 asm("a5") = a5;
  register s64 x17 asm("a7") = n;
  asm volatile("ecall" : "+r"(x10) : "r"(x11), "r"(x12), "r"(x13), "r"(x14), "r"(x15), "r"(x17) : "memory");
  return x10;
}}

static s64 sys_openat(s64 dirfd, const char *path, s64 flags, s64 mode) {{
  return syscall6(56, dirfd, (s64)path, flags, mode, 0, 0);
}}

static s64 sys_close(s64 fd) {{
  return syscall6(57, fd, 0, 0, 0, 0, 0);
}}

static s64 sys_read(s64 fd, void *buf, ulong count) {{
  return syscall6(63, fd, (s64)buf, count, 0, 0, 0);
}}

static s64 sys_write(s64 fd, const void *buf, ulong count) {{
  return syscall6(64, fd, (s64)buf, count, 0, 0, 0);
}}
{trace_helpers}
{soft_fp_half_helpers}

static void *sys_mmap(void *addr, ulong len, s64 prot, s64 flags, s64 fd, s64 off) {{
  return (void *)syscall6(222, (s64)addr, len, prot, flags, fd, off);
}}

static void sys_exit(s64 code) {{
  syscall6(93, code, 0, 0, 0, 0, 0);
  __builtin_unreachable();
}}

static s64 read_full(s64 fd, void *buf, ulong count) {{
  ulong done = 0;
  while (done < count) {{
    s64 ret = sys_read(fd, (char *)buf + done, count - done);
    if (ret <= 0)
      return ret;
    done += (ulong)ret;
  }}
  return (s64)done;
}}

static s64 write_full(s64 fd, const void *buf, ulong count) {{
  ulong done = 0;
  while (done < count) {{
    s64 ret = sys_write(fd, (const char *)buf + done, count - done);
    if (ret <= 0)
      return ret;
    done += (ulong)ret;
  }}
  return (s64)done;
}}

static unsigned int parse_u32(const char *text) {{
  unsigned int value = 0;
  for (const char *p = text; *p; ++p) {{
    if (*p < '0' || *p > '9')
      sys_exit(10);
    value = value * 10u + (unsigned int)(*p - '0');
  }}
  return value;
}}

static struct allocation_record allocation_records[512];
static ulong allocation_record_count = 0;

static void register_allocation(void *base, ulong size) {{
  if (base == (void *)0 || size == 0)
    return;
  if (allocation_record_count >= (sizeof(allocation_records) / sizeof(allocation_records[0])))
    return;
  allocation_records[allocation_record_count].base = (char *)base;
  allocation_records[allocation_record_count].size = size;
  allocation_record_count++;
}}

static int lookup_allocation(void *ptr, char **baseOut, ulong *sizeOut, ulong *offsetOut) {{
  ulong addr = (ulong)ptr;
  for (ulong index = allocation_record_count; index != 0; --index) {{
    char *base = allocation_records[index - 1].base;
    ulong size = allocation_records[index - 1].size;
    ulong baseAddr = (ulong)base;
    if (addr >= baseAddr && addr < baseAddr + size) {{
      *baseOut = base;
      *sizeOut = size;
      *offsetOut = addr - baseAddr;
      return 1;
    }}
  }}
  return 0;
}}

static int compute_required_span_bytes(s64 rank, const s64 *sizes, const s64 *strides,
                                       s64 elemSize, ulong *requiredBytesOut) {{
  if (elemSize <= 0)
    return 0;
  if (rank == 0) {{
    *requiredBytesOut = (ulong)elemSize;
    return 1;
  }}
  ulong lastElementIndex = 0;
  for (s64 axis = 0; axis < rank; ++axis) {{
    if (sizes[axis] <= 0) {{
      *requiredBytesOut = 0;
      return 1;
    }}
    if (strides[axis] <= 0)
      return 0;
    lastElementIndex += (ulong)(sizes[axis] - 1) * (ulong)strides[axis];
  }}
  *requiredBytesOut = lastElementIndex * (ulong)elemSize + (ulong)elemSize;
  return 1;
}}

static void *alloc_rw_buffer(ulong size) {{
  ulong mapSize = size == 0 ? 1 : size;
  void *buf = sys_mmap((void *)0, mapSize, 0x1 | 0x2, 0x02 | 0x20, -1, 0);
  register_allocation(buf, mapSize);
  return buf;
}}

{trace_next_head_extend_block}

static void install_fake_tls(void) {{
  void *tlsBuf = alloc_rw_buffer(262144);
  ulong fakeTp = (ulong)tlsBuf + 131072;
  asm volatile("mv tp, %0" : : "r"(fakeTp) : "memory");
{trace_after_tls_setup}
}}

__attribute__((used, noinline)) static void *malloc_impl(ulong size, ulong callerRa,
                                                          ulong *rewrittenRa,
                                                          char *callerFrame,
                                                          char *callerSp) {{
  ulong rewrittenLaterNextHeadRa = 0;
{trace_malloc_block}
  void *buf = alloc_rw_buffer(size);
{trace_malloc_result_block}
{trace_malloc_caller_block}
{trace_dealloc_handoff_block}
  *rewrittenRa = rewrittenLaterNextHeadRa;
  if (rewrittenLaterNextHeadRa != 0)
    return buf;
  *rewrittenRa = 0;
{malloc_return_rewrite_block}
  return buf;
}}

__attribute__((naked)) void *malloc(ulong size) {{
  __asm__ volatile(
      "addi sp, sp, -32\\n"
      "sd ra, 24(sp)\\n"
      "sd zero, 8(sp)\\n"
      "mv a1, ra\\n"
      "addi a2, sp, 8\\n"
      "mv a3, s0\\n"
      "addi a4, sp, 32\\n"
      "call malloc_impl\\n"
      "ld t0, 8(sp)\\n"
      "beqz t0, 1f\\n"
      "mv ra, t0\\n"
      "j 2f\\n"
      "1:\\n"
      "ld ra, 24(sp)\\n"
      "2:\\n"
      "addi sp, sp, 32\\n"
      "ret\\n");
}}

void free(void *ptr) {{
  (void)ptr;
}}

void *memcpy(void *dst, const void *src, ulong count) {{
  char *d = (char *)dst;
  const char *s = (const char *)src;
  for (ulong i = 0; i < count; ++i)
    d[i] = s[i];
  return dst;
}}

struct unranked_memref_char {{
  s64 rank;
  void *descriptor;
}};

struct memref_descriptor_header {{
  char *base_ptr;
  char *data;
  s64 offset;
}};

void memrefCopy(s64 elemSize, struct unranked_memref_char *srcArg,
                struct unranked_memref_char *dstArg) {{
  s64 rank = srcArg->rank;
  struct memref_descriptor_header *src =
      (struct memref_descriptor_header *)srcArg->descriptor;
  struct memref_descriptor_header *dst =
      (struct memref_descriptor_header *)dstArg->descriptor;
  s64 *srcSizes =
      (s64 *)((char *)srcArg->descriptor + sizeof(struct memref_descriptor_header));
  s64 *srcStrides = srcSizes + rank;
  s64 *dstSizes =
      (s64 *)((char *)dstArg->descriptor + sizeof(struct memref_descriptor_header));
  s64 *dstStrides = dstSizes + rank;
{memref_trace_block}

  for (s64 axis = 0; axis < rank; ++axis)
    if (srcSizes[axis] == 0)
      return;

  char *srcPtr = src->data + src->offset * elemSize;
  char *dstPtr = dst->data + dst->offset * elemSize;
{memref_trace_ptr_block}
  if (rank == 0) {{
    memcpy(dstPtr, srcPtr, (ulong)elemSize);
    return;
  }}

  s64 repairedDstStrides[rank];
  s64 *effectiveDstStrides = dstStrides;
  char *dstAllocBase = (char *)0;
  ulong dstAllocSize = 0;
  ulong dstAllocOffset = 0;
  int haveDstAllocation = lookup_allocation(dstPtr, &dstAllocBase, &dstAllocSize, &dstAllocOffset);
  ulong requiredDstBytes = 0;
  int repairDstStrides = 0;
  s64 runningStride = 1;
  for (s64 axis = rank - 1;; --axis) {{
    repairedDstStrides[axis] = runningStride;
    runningStride *= dstSizes[axis];
    if (axis == 0)
      break;
  }}
  for (s64 axis = 0; axis < rank; ++axis) {{
    if (dstStrides[axis] <= 0) {{
      repairDstStrides = 1;
      break;
    }}
  }}
  if (!repairDstStrides && !compute_required_span_bytes(rank, dstSizes, dstStrides, elemSize, &requiredDstBytes))
    repairDstStrides = 1;
  if (!repairDstStrides && haveDstAllocation && dstAllocOffset + requiredDstBytes > dstAllocSize)
    repairDstStrides = 1;
  if (repairDstStrides) {{
    effectiveDstStrides = repairedDstStrides;
    for (s64 axis = 0; axis < rank; ++axis)
      dstStrides[axis] = repairedDstStrides[axis];
  }}
{memref_trace_span_block}
{memref_trace_repair_block}

  s64 indices[rank];
  s64 srcStrideBytes[rank];
  s64 dstStrideBytes[rank];
  for (s64 axis = 0; axis < rank; ++axis) {{
    indices[axis] = 0;
    srcStrideBytes[axis] = srcStrides[axis] * elemSize;
    dstStrideBytes[axis] = effectiveDstStrides[axis] * elemSize;
  }}

  s64 readIndex = 0;
  s64 writeIndex = 0;
  for (;;) {{
{memref_trace_first_copy_block}
    memcpy(dstPtr + writeIndex, srcPtr + readIndex, (ulong)elemSize);
    for (s64 axis = rank - 1;; --axis) {{
      s64 newIndex = ++indices[axis];
      readIndex += srcStrideBytes[axis];
      writeIndex += dstStrideBytes[axis];
      if (srcSizes[axis] != newIndex)
        break;
      if (axis == 0)
        return;
      indices[axis] = 0;
      readIndex -= srcSizes[axis] * srcStrideBytes[axis];
      writeIndex -= dstSizes[axis] * dstStrideBytes[axis];
    }}
  }}
}}

static void *load_arg_buffer(const char *path, ulong size) {{
  if (size == 0)
    return (void *)0;
  void *buf = alloc_rw_buffer(size);
  s64 fd = sys_openat(-100, path, 0, 0);
  if (fd < 0)
    sys_exit(3);
  if (read_full(fd, buf, size) < 0)
    sys_exit(4);
  sys_close(fd);
  return buf;
}}

static void save_arg_buffer(const char *path, void *buf, ulong size) {{
  s64 fd = sys_openat(-100, path, 0x1 | 0x40 | 0x200, 0644);
  if (fd < 0)
    sys_exit(5);
  if (size > 0 && write_full(fd, buf, size) < 0)
    sys_exit(6);
  sys_close(fd);
}}

extern void {kernel_name}({", ".join(extern_args)});

__attribute__((noreturn, used)) void triton_guest_start(ulong *entry_sp) {{
  ulong argc = entry_sp[0];
  char **argv = (char **)&entry_sp[1];
  struct arg_meta metas[{len(signature_items)}];
  s64 active_tensor_count = 0;

  if (argc < {5 + total_pointer_args})
    sys_exit(2);
{trace_after_argc}

  s64 fd = sys_openat(-100, argv[1], 0, 0);
  if (fd < 0)
    sys_exit(1);
{trace_after_open}
  s64 meta_read = read_full(fd, metas, sizeof(metas));
  if (meta_read < 0)
    sys_exit(7);
{trace_after_read}
  sys_close(fd);

  unsigned int grid_x = parse_u32(argv[2]);
  unsigned int grid_y = parse_u32(argv[3]);
  unsigned int grid_z = parse_u32(argv[4]);
{trace_after_grid}
{chr(10).join(setup_lines)}
{trace_after_tensor_setup}
  install_fake_tls();
{trace_before_call}
{kernel_call}
{trace_after_call}
{chr(10).join(save_lines)}
  sys_exit(0);
}}

__attribute__((naked)) void _start(void) {{
  __asm__ volatile(
      "mv a0, sp\\n"
      "tail triton_guest_start\\n");
}}
"""


def _generate_riscv_guest_src(signature_items, kernel_name: str, packed_metadata) -> str:
    def _c_scalar_type(ty: str) -> str:
        return {
            "i1": "int",
            "i8": "signed char",
            "i16": "short",
            "i32": "int",
            "i64": "long long",
            "u32": "unsigned int",
            "u64": "unsigned long long",
            "fp16": "unsigned short",
            "bf16": "unsigned short",
            "fp32": "float",
            "f32": "float",
            "fp64": "double",
        }[ty]

    def _pointer_element_bytes(ty: str) -> int:
        return {
            "i8": 1,
            "fp16": 2,
            "bf16": 2,
            "fp32": 4,
            "f32": 4,
            "fp64": 8,
        }[ty[1:]]

    if packed_metadata.get("qemu_explicit_abi_args", []):
        return _generate_riscv_explicit_hivm_guest_src(
            signature_items, kernel_name, packed_metadata
        )

    launch_arg_layout = packed_metadata.get("qemu_launch_arg_layout", "")
    total_memref_args = int(packed_metadata.get("qemu_total_memref_args", 0))
    trailing_launch_args = int(packed_metadata.get("qemu_trailing_launch_args", 0))
    hidden_memref_args = int(packed_metadata.get("qemu_hidden_memref_args", 0))
    pointer_arg_order = [
        int(arg_index) for arg_index in packed_metadata.get("qemu_pointer_arg_order", [])
    ]
    use_ttadapter_abi = (
        launch_arg_layout == "program_num_program_id"
        and trailing_launch_args == 6
        and total_memref_args > 0
    )
    guest_trace_enabled = _env_flag_enabled("TRITON_QEMU_GUEST_TRACE")

    extern_args: List[str] = []
    scalar_extern_args: List[str] = []
    setup_lines: List[str] = []
    call_args: List[str] = []
    scalar_call_args: List[str] = []
    save_lines: List[str] = []
    ptr_index = 0
    pointer_specs = []
    ptr_arg_offset = 5 if use_ttadapter_abi else 2

    for arg_index, (_, ty) in enumerate(signature_items):
        if ty.startswith("*"):
            var_name = f"arg{arg_index}"
            setup_lines.append(
                f"  void *{var_name} = load_arg_buffer(argv[{ptr_arg_offset + ptr_index}], metas[{arg_index}].size_bytes);"
            )
            save_lines.append(
                f"  save_arg_buffer(argv[{ptr_arg_offset + ptr_index}], {var_name}, metas[{arg_index}].size_bytes);"
            )
            pointer_specs.append(
                {
                    "arg_index": arg_index,
                    "var_name": var_name,
                    "elem_bytes": _pointer_element_bytes(ty),
                }
            )
            if not use_ttadapter_abi:
                extern_args.append(f"void *{var_name}")
                call_args.append(var_name)
            else:
                setup_lines.append(f"  s64 {var_name}_elements = 0;")
                setup_lines.append(
                    f"""  if (metas[{arg_index}].size_bytes != 0) {{
    expected_pointer_count++;
    if ({var_name} == (void *)0)
      sys_exit(11);
    if (metas[{arg_index}].size_bytes % {pointer_specs[-1]["elem_bytes"]} != 0)
      sys_exit(8);
    {var_name}_elements = (s64)(metas[{arg_index}].size_bytes / {pointer_specs[-1]["elem_bytes"]});
    active_tensor_count++;
  }}"""
                )
            ptr_index += 1
            continue

        c_type = _c_scalar_type(ty)
        var_name = f"arg{arg_index}"
        if use_ttadapter_abi:
            scalar_extern_args.append(f"{c_type} {var_name}")
        else:
            extern_args.append(f"{c_type} {var_name}")
        if ty in ("fp32", "f32"):
            setup_lines.append(
                f"  union {{ unsigned int u; float f; }} {var_name}_bits; {var_name}_bits.u = (unsigned int)metas[{arg_index}].value_bits; float {var_name} = {var_name}_bits.f;"
            )
        elif ty == "fp64":
            setup_lines.append(
                f"  union {{ unsigned long long u; double f; }} {var_name}_bits; {var_name}_bits.u = metas[{arg_index}].value_bits; double {var_name} = {var_name}_bits.f;"
            )
        elif ty in ("fp16", "bf16"):
            setup_lines.append(
                f"  unsigned short {var_name} = (unsigned short)metas[{arg_index}].value_bits;"
            )
        else:
            setup_lines.append(
                f"  {c_type} {var_name} = ({c_type})metas[{arg_index}].value_bits;"
            )
        if use_ttadapter_abi:
            scalar_call_args.append(var_name)
        else:
            call_args.append(var_name)

    if use_ttadapter_abi:
        if hidden_memref_args + len(pointer_specs) != total_memref_args:
            raise RuntimeError(
                "RISCV guest launcher could not reconcile TTAdapter memref metadata "
                f"(total={total_memref_args}, hidden={hidden_memref_args}, pointers={len(pointer_specs)})"
            )
        if not pointer_arg_order:
            pointer_arg_order = [spec["arg_index"] for spec in pointer_specs]
        ordered_pointer_specs = []
        pointer_specs_by_arg = {spec["arg_index"]: spec for spec in pointer_specs}
        for arg_index in pointer_arg_order:
            spec = pointer_specs_by_arg.get(arg_index)
            if spec is None:
                raise RuntimeError(
                    f"RISCV guest launcher pointer order references unknown arg index {arg_index}"
                )
            ordered_pointer_specs.append(spec)
        if len(ordered_pointer_specs) != len(pointer_specs):
            raise RuntimeError(
                "RISCV guest launcher pointer order does not cover every pointer argument "
                f"(ordered={len(ordered_pointer_specs)}, pointers={len(pointer_specs)})"
            )

        for hidden_idx in range(hidden_memref_args):
            extern_args.extend(
                [
                    f"void *hidden{hidden_idx}_base",
                    f"void *hidden{hidden_idx}_data",
                    f"s64 hidden{hidden_idx}_offset",
                    f"s64 hidden{hidden_idx}_size",
                    f"s64 hidden{hidden_idx}_stride",
                ]
            )
            call_args.extend(["(void *)0", "(void *)0", "0", "0", "1"])

        for tensor_idx, spec in enumerate(ordered_pointer_specs):
            extern_args.extend(
                [
                    f"void *tensor{tensor_idx}_base",
                    f"void *tensor{tensor_idx}_data",
                    f"s64 tensor{tensor_idx}_offset",
                    f"s64 tensor{tensor_idx}_size",
                    f"s64 tensor{tensor_idx}_stride",
                ]
            )
            call_args.extend(
                [
                    spec["var_name"],
                    spec["var_name"],
                    "0",
                    f"{spec['var_name']}_elements",
                    "1",
                ]
            )

        extern_args.extend(scalar_extern_args)
        call_args.extend(scalar_call_args)

        extern_args.extend(
            [
                "unsigned int grid_x",
                "unsigned int grid_y",
                "unsigned int grid_z",
                "unsigned int program_id_x",
                "unsigned int program_id_y",
                "unsigned int program_id_z",
            ]
        )
        kernel_call = f"""  for (unsigned int program_id_z = 0; program_id_z < grid_z; ++program_id_z) {{
    for (unsigned int program_id_y = 0; program_id_y < grid_y; ++program_id_y) {{
      for (unsigned int program_id_x = 0; program_id_x < grid_x; ++program_id_x) {{
        {kernel_name}({", ".join(call_args + ["grid_x", "grid_y", "grid_z", "program_id_x", "program_id_y", "program_id_z"])});
      }}
    }}
  }}"""
        trace_helpers = ""
        trace_after_argc = ""
        trace_after_open = ""
        trace_after_read = ""
        trace_after_grid = ""
        trace_after_tensor_setup = ""
        memref_trace_block = ""
        memref_trace_repair_block = ""
        if guest_trace_enabled:
            trace_helpers = """static ulong trace_cstr_len(const char *text) {
  ulong len = 0;
  while (text[len] != 0)
    len++;
  return len;
}

static void trace_literal(const char *text) {
  sys_write(2, text, trace_cstr_len(text));
}

static void trace_u64(ulong value) {
  char buf[32];
  int len = 0;
  if (value == 0) {
    buf[len++] = '0';
  } else {
    while (value != 0) {
      buf[len++] = (char)('0' + (value % 10));
      value /= 10;
    }
    for (int left = 0, right = len - 1; left < right; ++left, --right) {
      char tmp = buf[left];
      buf[left] = buf[right];
      buf[right] = tmp;
    }
  }
  sys_write(2, buf, (ulong)len);
}

static void trace_s64(s64 value) {
  if (value < 0) {
    char minus = '-';
    sys_write(2, &minus, 1);
    trace_u64((ulong)(-value));
    return;
  }
  trace_u64((ulong)value);
}
"""
            trace_after_argc = """  trace_literal("TRACE argc=");
  trace_u64(argc);
  trace_literal("\\n");
"""
            trace_after_open = """  trace_literal("TRACE meta-fd=");
  trace_s64(fd);
  trace_literal("\\n");
"""
            trace_after_read = """  trace_literal("TRACE meta-read=");
  trace_s64(meta_read);
  trace_literal("\\n");
"""
            trace_after_grid = """  trace_literal("TRACE grid=");
  trace_u64((ulong)grid_x);
  trace_literal(",");
  trace_u64((ulong)grid_y);
  trace_literal(",");
  trace_u64((ulong)grid_z);
  trace_literal("\\n");
"""
            trace_after_tensor_setup = """  trace_literal("TRACE active-tensors=");
  trace_u64((ulong)active_tensor_count);
  trace_literal("\\n");
"""
            memref_trace_block = """  trace_literal("TRACE memrefCopy rank=");
  trace_s64(rank);
  trace_literal(" elem=");
  trace_s64(elemSize);
  trace_literal(" srcData=");
  trace_u64((ulong)src->data);
  trace_literal(" dstData=");
  trace_u64((ulong)dst->data);
  trace_literal(" srcOff=");
  trace_s64(src->offset);
  trace_literal(" dstOff=");
  trace_s64(dst->offset);
  trace_literal("\\n");
  if (rank > 0) {
    trace_literal("TRACE memrefCopy dim0=");
    trace_s64(srcSizes[0]);
    trace_literal("/");
    trace_s64(srcStrides[0]);
    trace_literal(" -> ");
    trace_s64(dstSizes[0]);
    trace_literal("/");
    trace_s64(dstStrides[0]);
    if (rank > 1) {
      trace_literal(" dim1=");
      trace_s64(srcSizes[1]);
      trace_literal("/");
      trace_s64(srcStrides[1]);
      trace_literal(" -> ");
      trace_s64(dstSizes[1]);
      trace_literal("/");
      trace_s64(dstStrides[1]);
    }
    trace_literal("\\n");
  }
"""
        return f"""typedef unsigned long ulong;
typedef unsigned long long u64;
typedef long s64;

struct arg_meta {{
  u64 size_bytes;
  u64 value_bits;
}};

static s64 syscall6(s64 n, s64 a0, s64 a1, s64 a2, s64 a3, s64 a4, s64 a5) {{
  register s64 x10 asm("a0") = a0;
  register s64 x11 asm("a1") = a1;
  register s64 x12 asm("a2") = a2;
  register s64 x13 asm("a3") = a3;
  register s64 x14 asm("a4") = a4;
  register s64 x15 asm("a5") = a5;
  register s64 x17 asm("a7") = n;
  asm volatile("ecall" : "+r"(x10) : "r"(x11), "r"(x12), "r"(x13), "r"(x14), "r"(x15), "r"(x17) : "memory");
  return x10;
}}

static s64 sys_openat(s64 dirfd, const char *path, s64 flags, s64 mode) {{
  return syscall6(56, dirfd, (s64)path, flags, mode, 0, 0);
}}

static s64 sys_close(s64 fd) {{
  return syscall6(57, fd, 0, 0, 0, 0, 0);
}}

static s64 sys_read(s64 fd, void *buf, ulong count) {{
  return syscall6(63, fd, (s64)buf, count, 0, 0, 0);
}}

static s64 sys_write(s64 fd, const void *buf, ulong count) {{
  return syscall6(64, fd, (s64)buf, count, 0, 0, 0);
}}
{trace_helpers}

static void *sys_mmap(void *addr, ulong len, s64 prot, s64 flags, s64 fd, s64 off) {{
  return (void *)syscall6(222, (s64)addr, len, prot, flags, fd, off);
}}

static void sys_exit(s64 code) {{
  syscall6(93, code, 0, 0, 0, 0, 0);
  __builtin_unreachable();
}}

static s64 read_full(s64 fd, void *buf, ulong count) {{
  ulong done = 0;
  while (done < count) {{
    s64 ret = sys_read(fd, (char *)buf + done, count - done);
    if (ret <= 0)
      return ret;
    done += (ulong)ret;
  }}
  return (s64)done;
}}

static s64 write_full(s64 fd, const void *buf, ulong count) {{
  ulong done = 0;
  while (done < count) {{
    s64 ret = sys_write(fd, (const char *)buf + done, count - done);
    if (ret <= 0)
      return ret;
    done += (ulong)ret;
  }}
  return (s64)done;
}}

static unsigned int parse_u32(const char *text) {{
  unsigned int value = 0;
  for (const char *p = text; *p; ++p) {{
    if (*p < '0' || *p > '9')
      sys_exit(10);
    value = value * 10u + (unsigned int)(*p - '0');
  }}
  return value;
}}

static void *alloc_rw_buffer(ulong size) {{
  if (size == 0)
    return (void *)0;
  return sys_mmap((void *)0, size, 0x1 | 0x2, 0x02 | 0x20, -1, 0);
}}

void *malloc(ulong size) {{
  return alloc_rw_buffer(size);
}}

void free(void *ptr) {{
  (void)ptr;
}}

void *memcpy(void *dst, const void *src, ulong count) {{
  char *d = (char *)dst;
  const char *s = (const char *)src;
  for (ulong i = 0; i < count; ++i)
    d[i] = s[i];
  return dst;
}}

struct unranked_memref_char {{
  s64 rank;
  void *descriptor;
}};

struct memref_descriptor_header {{
  char *base_ptr;
  char *data;
  s64 offset;
}};

void memrefCopy(s64 elemSize, struct unranked_memref_char *srcArg,
                struct unranked_memref_char *dstArg) {{
  s64 rank = srcArg->rank;
  struct memref_descriptor_header *src =
      (struct memref_descriptor_header *)srcArg->descriptor;
  struct memref_descriptor_header *dst =
      (struct memref_descriptor_header *)dstArg->descriptor;
  s64 *srcSizes =
      (s64 *)((char *)srcArg->descriptor + sizeof(struct memref_descriptor_header));
  s64 *srcStrides = srcSizes + rank;
  s64 *dstSizes =
      (s64 *)((char *)dstArg->descriptor + sizeof(struct memref_descriptor_header));
  s64 *dstStrides = dstSizes + rank;
{memref_trace_block}

  for (s64 axis = 0; axis < rank; ++axis)
    if (srcSizes[axis] == 0)
      return;

  char *srcPtr = src->data + src->offset * elemSize;
  char *dstPtr = dst->data + dst->offset * elemSize;
  if (rank == 0) {{
    memcpy(dstPtr, srcPtr, (ulong)elemSize);
    return;
  }}

  s64 repairedDstStrides[rank];
  s64 *effectiveDstStrides = dstStrides;
  s64 totalDstElements = 1;
  int repairDstStrides = 0;
  for (s64 axis = 0; axis < rank; ++axis)
    totalDstElements *= dstSizes[axis];
  s64 runningStride = 1;
  for (s64 axis = rank - 1;; --axis) {{
    repairedDstStrides[axis] = runningStride;
    runningStride *= dstSizes[axis];
    if (axis == 0)
      break;
  }}
  for (s64 axis = 0; axis < rank; ++axis) {{
    if (dstStrides[axis] <= 0 ||
        (dst->offset == 0 && totalDstElements > 0 && dstStrides[axis] > totalDstElements) ||
        (dst->offset == 0 && axis + 1 < rank && repairedDstStrides[axis] > 0 &&
         dstStrides[axis] >= repairedDstStrides[axis] * 2)) {{
      repairDstStrides = 1;
      break;
    }}
  }}
  if (!repairDstStrides && dst->offset == 0 && dstStrides[rank - 1] != 1)
    repairDstStrides = 1;
  if (repairDstStrides) {{
    effectiveDstStrides = repairedDstStrides;
  }}
{memref_trace_repair_block}

  s64 indices[rank];
  s64 srcStrideBytes[rank];
  s64 dstStrideBytes[rank];
  for (s64 axis = 0; axis < rank; ++axis) {{
    indices[axis] = 0;
    srcStrideBytes[axis] = srcStrides[axis] * elemSize;
    dstStrideBytes[axis] = effectiveDstStrides[axis] * elemSize;
  }}

  s64 readIndex = 0;
  s64 writeIndex = 0;
  for (;;) {{
    memcpy(dstPtr + writeIndex, srcPtr + readIndex, (ulong)elemSize);
    for (s64 axis = rank - 1;; --axis) {{
      s64 newIndex = ++indices[axis];
      readIndex += srcStrideBytes[axis];
      writeIndex += dstStrideBytes[axis];
      if (srcSizes[axis] != newIndex)
        break;
      if (axis == 0)
        return;
      indices[axis] = 0;
      readIndex -= srcSizes[axis] * srcStrideBytes[axis];
      writeIndex -= dstSizes[axis] * dstStrideBytes[axis];
    }}
  }}
}}

static void *load_arg_buffer(const char *path, ulong size) {{
  if (size == 0)
    return (void *)0;
  void *buf = alloc_rw_buffer(size);
  s64 fd = sys_openat(-100, path, 0, 0);
  if (fd < 0)
    sys_exit(3);
  if (read_full(fd, buf, size) < 0)
    sys_exit(4);
  sys_close(fd);
  return buf;
}}

static void save_arg_buffer(const char *path, void *buf, ulong size) {{
  s64 fd = sys_openat(-100, path, 0x1 | 0x40 | 0x200, 0644);
  if (fd < 0)
    sys_exit(5);
  if (size > 0 && write_full(fd, buf, size) < 0)
    sys_exit(6);
  sys_close(fd);
}}

extern void {kernel_name}({", ".join(extern_args)});

__attribute__((noreturn, used)) void triton_guest_start(ulong *entry_sp) {{
  ulong argc = entry_sp[0];
  char **argv = (char **)&entry_sp[1];
  struct arg_meta metas[{len(signature_items)}];
  int expected_pointer_count = 0;
  int active_tensor_count = 0;

{trace_after_argc}
  if (argc < {ptr_arg_offset + len(pointer_specs)})
    sys_exit(2);

  s64 fd = sys_openat(-100, argv[1], 0, 0);
{trace_after_open}
  if (fd < 0)
    sys_exit(1);
  s64 meta_read = read_full(fd, metas, sizeof(metas));
{trace_after_read}
  if (meta_read < 0)
    sys_exit(7);
  sys_close(fd);

  unsigned int grid_x = parse_u32(argv[2]);
  unsigned int grid_y = parse_u32(argv[3]);
  unsigned int grid_z = parse_u32(argv[4]);
{trace_after_grid}
{chr(10).join(setup_lines)}
{trace_after_tensor_setup}
  if (active_tensor_count != expected_pointer_count)
    sys_exit(9);
{kernel_call}
{chr(10).join(save_lines)}
  sys_exit(0);
}}

__attribute__((naked)) void _start(void) {{
  __asm__ volatile(
      "mv a0, sp\\n"
      "tail triton_guest_start\\n");
}}
"""

    return f"""typedef unsigned long ulong;
typedef unsigned long long u64;
typedef long s64;

struct arg_meta {{
  u64 size_bytes;
  u64 value_bits;
}};

static s64 syscall6(s64 n, s64 a0, s64 a1, s64 a2, s64 a3, s64 a4, s64 a5) {{
  register s64 x10 asm("a0") = a0;
  register s64 x11 asm("a1") = a1;
  register s64 x12 asm("a2") = a2;
  register s64 x13 asm("a3") = a3;
  register s64 x14 asm("a4") = a4;
  register s64 x15 asm("a5") = a5;
  register s64 x17 asm("a7") = n;
  asm volatile("ecall" : "+r"(x10) : "r"(x11), "r"(x12), "r"(x13), "r"(x14), "r"(x15), "r"(x17) : "memory");
  return x10;
}}

static s64 sys_openat(s64 dirfd, const char *path, s64 flags, s64 mode) {{
  return syscall6(56, dirfd, (s64)path, flags, mode, 0, 0);
}}

static s64 sys_close(s64 fd) {{
  return syscall6(57, fd, 0, 0, 0, 0, 0);
}}

static s64 sys_lseek(s64 fd, s64 off, s64 whence) {{
  return syscall6(62, fd, off, whence, 0, 0, 0);
}}

static s64 sys_read(s64 fd, void *buf, ulong count) {{
  return syscall6(63, fd, (s64)buf, count, 0, 0, 0);
}}

static s64 sys_write(s64 fd, const void *buf, ulong count) {{
  return syscall6(64, fd, (s64)buf, count, 0, 0, 0);
}}

static void *sys_mmap(void *addr, ulong len, s64 prot, s64 flags, s64 fd, s64 off) {{
  return (void *)syscall6(222, (s64)addr, len, prot, flags, fd, off);
}}

static void sys_exit(s64 code) {{
  syscall6(93, code, 0, 0, 0, 0, 0);
  __builtin_unreachable();
}}

static s64 read_full(s64 fd, void *buf, ulong count) {{
  ulong done = 0;
  while (done < count) {{
    s64 ret = sys_read(fd, (char *)buf + done, count - done);
    if (ret <= 0)
      return ret;
    done += (ulong)ret;
  }}
  return (s64)done;
}}

static s64 write_full(s64 fd, const void *buf, ulong count) {{
  ulong done = 0;
  while (done < count) {{
    s64 ret = sys_write(fd, (const char *)buf + done, count - done);
    if (ret <= 0)
      return ret;
    done += (ulong)ret;
  }}
  return (s64)done;
}}

static void *alloc_rw_buffer(ulong size) {{
  if (size == 0)
    return (void *)0;
  return sys_mmap((void *)0, size, 0x1 | 0x2, 0x02 | 0x20, -1, 0);
}}

void *malloc(ulong size) {{
  return alloc_rw_buffer(size);
}}

void free(void *ptr) {{
  (void)ptr;
}}

void *memcpy(void *dst, const void *src, ulong count) {{
  char *d = (char *)dst;
  const char *s = (const char *)src;
  for (ulong i = 0; i < count; ++i)
    d[i] = s[i];
  return dst;
}}

struct unranked_memref_char {{
  s64 rank;
  void *descriptor;
}};

struct memref_descriptor_header {{
  char *base_ptr;
  char *data;
  s64 offset;
}};

void memrefCopy(s64 elemSize, struct unranked_memref_char *srcArg,
                struct unranked_memref_char *dstArg) {{
  s64 rank = srcArg->rank;
  struct memref_descriptor_header *src =
      (struct memref_descriptor_header *)srcArg->descriptor;
  struct memref_descriptor_header *dst =
      (struct memref_descriptor_header *)dstArg->descriptor;
  s64 *srcSizes =
      (s64 *)((char *)srcArg->descriptor + sizeof(struct memref_descriptor_header));
  s64 *srcStrides = srcSizes + rank;
  s64 *dstSizes =
      (s64 *)((char *)dstArg->descriptor + sizeof(struct memref_descriptor_header));
  s64 *dstStrides = dstSizes + rank;

  for (s64 axis = 0; axis < rank; ++axis)
    if (srcSizes[axis] == 0)
      return;

  char *srcPtr = src->data + src->offset * elemSize;
  char *dstPtr = dst->data + dst->offset * elemSize;
  if (rank == 0) {{
    memcpy(dstPtr, srcPtr, (ulong)elemSize);
    return;
  }}

  s64 indices[rank];
  s64 srcStrideBytes[rank];
  s64 dstStrideBytes[rank];
  for (s64 axis = 0; axis < rank; ++axis) {{
    indices[axis] = 0;
    srcStrideBytes[axis] = srcStrides[axis] * elemSize;
    dstStrideBytes[axis] = dstStrides[axis] * elemSize;
  }}

  s64 readIndex = 0;
  s64 writeIndex = 0;
  for (;;) {{
    memcpy(dstPtr + writeIndex, srcPtr + readIndex, (ulong)elemSize);
    for (s64 axis = rank - 1;; --axis) {{
      s64 newIndex = ++indices[axis];
      readIndex += srcStrideBytes[axis];
      writeIndex += dstStrideBytes[axis];
      if (srcSizes[axis] != newIndex)
        break;
      if (axis == 0)
        return;
      indices[axis] = 0;
      readIndex -= srcSizes[axis] * srcStrideBytes[axis];
      writeIndex -= dstSizes[axis] * dstStrideBytes[axis];
    }}
  }}
}}

static void *load_arg_buffer(const char *path, ulong size) {{
  if (size == 0)
    return (void *)0;
  void *buf = alloc_rw_buffer(size);
  s64 fd = sys_openat(-100, path, 0, 0);
  if (fd < 0)
    sys_exit(3);
  if (read_full(fd, buf, size) < 0)
    sys_exit(4);
  sys_close(fd);
  return buf;
}}

static void save_arg_buffer(const char *path, void *buf, ulong size) {{
  s64 fd = sys_openat(-100, path, 0x1 | 0x40 | 0x200, 0644);
  if (fd < 0)
    sys_exit(5);
  if (size > 0 && write_full(fd, buf, size) < 0)
    sys_exit(6);
  sys_close(fd);
}}

extern void {kernel_name}({", ".join(extern_args)});

__attribute__((noreturn, used)) void triton_guest_start(ulong *entry_sp) {{
  ulong argc = entry_sp[0];
  char **argv = (char **)&entry_sp[1];
  struct arg_meta metas[{len(signature_items)}];

  if (argc < {ptr_arg_offset + ptr_index})
    sys_exit(2);

  s64 fd = sys_openat(-100, argv[1], 0, 0);
  if (fd < 0)
    sys_exit(1);
  if (read_full(fd, metas, sizeof(metas)) < 0)
    sys_exit(7);
  sys_close(fd);

{chr(10).join(setup_lines)}
  {kernel_name}({", ".join(call_args)});
{chr(10).join(save_lines)}
  sys_exit(0);
}}

__attribute__((naked)) void _start(void) {{
  __asm__ volatile(
      "mv a0, sp\\n"
      "tail triton_guest_start\\n");
}}
"""


def _get_runtime_artifact_dir(packed_metadata):
    emit_artifacts_dir = packed_metadata.get("emit_artifacts_dir", "")
    if not emit_artifacts_dir:
        return None
    artifact_dir = Path(emit_artifacts_dir) / packed_metadata["hash"]
    artifact_dir.mkdir(parents=True, exist_ok=True)
    return artifact_dir


def _emit_runtime_artifact(packed_metadata, name: str, content, binary: bool):
    artifact_dir = _get_runtime_artifact_dir(packed_metadata)
    if artifact_dir is None:
        return
    out_path = artifact_dir / name
    if binary:
        out_path.write_bytes(content)
    else:
        out_path.write_text(content)


def _emit_qemu_partition_debug_artifacts(
    packed_metadata,
    debug_prefix: str,
    cmd,
    meta_path: Path,
    ptr_paths,
    stdout_text: str,
    stderr_text: str,
):
    _emit_runtime_artifact(
        packed_metadata,
        f"{debug_prefix}_command.json",
        json.dumps(cmd, indent=2),
        binary=False,
    )
    _emit_runtime_artifact(
        packed_metadata,
        f"{debug_prefix}_meta.bin",
        meta_path.read_bytes(),
        binary=True,
    )
    for ptr_path in ptr_paths:
        staged_path = Path(ptr_path)
        _emit_runtime_artifact(
            packed_metadata,
            f"{debug_prefix}_{staged_path.name}",
            staged_path.read_bytes(),
            binary=True,
        )
    if stdout_text:
        _emit_runtime_artifact(
            packed_metadata,
            f"{debug_prefix}_stdout.txt",
            stdout_text,
            binary=False,
        )
    if stderr_text:
        _emit_runtime_artifact(
            packed_metadata,
            f"{debug_prefix}_stderr.txt",
            stderr_text,
            binary=False,
        )


def _truncate_log_text(text: str, limit: int = 4096) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... truncated {len(text) - limit} bytes ..."


def _emit_qemu_partition_execution_log(
    packed_metadata,
    partition_id: int,
    cmd,
    elf_path,
    grid_x: int,
    grid_y: int,
    grid_z: int,
    qemu_stack_size: int,
    result,
):
    payload = {
        "status": "passed" if result.returncode == 0 else "failed",
        "executed_by_qemu": True,
        "partition_id": partition_id,
        "returncode": result.returncode,
        "qemu_executable": str(cmd[0]) if cmd else "",
        "command": [str(item) for item in cmd],
        "kernel_elf": str(elf_path),
        "grid": [int(grid_x), int(grid_y), int(grid_z)],
        "qemu_stack_size": qemu_stack_size,
        "stdout": _truncate_log_text(result.stdout or ""),
        "stderr": _truncate_log_text(result.stderr or ""),
    }
    _emit_runtime_artifact(
        packed_metadata,
        f"partition{partition_id}_qemu_run.json",
        json.dumps(payload, indent=2),
        binary=False,
    )


# TODO: temporarily fake CPUUtils class
class CPUUtils(object):
    def __new__(cls):
        if not hasattr(cls, 'instance'):
            cls.instance = super(CPUUtils, cls).__new__(cls)
        return cls.instance

    def __init__(self):
        pass

    def get_device_properties(self, device):
        # temperoarily added properties to avoid triton-compiler complain
        # fetch available memory at runtime
        return {"max_shared_mem": 1}
    
    def load_binary(self, name, kernel, shared, device):
        # TODO (temperoarily fake function) load a binary from binary object to device
        # return value are: (mod, funcptr/handle, n_regs, n_spills)
        return None, kernel, 0, 0
    
class CPULauncher(object):
    def __init__(self, src, metadata):
        kernel_name = metadata.name.split()[0]
        self.signature_items = list(src.signature.items())
        self.constants = src.constants
        if _is_riscv_qemu_mode(metadata):
            self.launch = make_riscv_qemu_launcher(self.signature_items, kernel_name)
        else:
            launcher_src = generate_cpu_wrapper_src(self.constants, src.signature, kernel_name)
            self.launch = compile_module(launcher_src)

    def __call__(self, *args, **kwargs):
        self.launch(*args, **kwargs)


class CPUDriver:
    def __init__(self):
        self.utils = CPUUtils()
        self.launcher_cls = CPULauncher
        super().__init__()

    @classmethod
    def is_active(cls):
        return bool(os.getenv("TRITON_CPU_BACKEND_ARCH"))

    def get_current_target(self):
        arch = os.getenv("TRITON_CPU_BACKEND_ARCH", "host")
        return GPUTarget("cpu", arch, 0)

    def get_current_device(self):
        """
        Get current device
        """
        # TODO: dummy device-getter for cpu backend
        return 0

    def set_current_device(self, device):
        """
        Set current device as the given device
        """
        # TODO: dummy device-setter for cpu backend
        return

    def get_current_stream(self, device):
        """
        Get stream for current device
        """
        # TODO: dummy stream api for cpu backend.
        return 0

    def get_benchmarker(self):
        from triton.testing import do_bench
        return do_bench

    def get_device_interface(self):
        return None

    def get_empty_cache_for_benchmark(self):
        return torch.empty(1, dtype=torch.int8, device="cpu")

# the template is from triton-adapter HEAD. Wrapping the generated kernel assembly into a python module
def generate_cpu_wrapper_src(constants, signature, kernel_name):
    return f"""
#include <Python.h>

static PyObject *launch(PyObject *self, PyObject *args) {{
  PyErr_SetString(
      PyExc_NotImplementedError,
      "Native host CPU launcher is not implemented for Ascend Triton; use the RISCV/QEMU path instead.");
  return NULL;
}}

static PyMethodDef ModuleMethods[] = {{
    {{"launch", launch, METH_VARARGS, "Fallback CPU launcher entry point."}},
    {{NULL, NULL, 0, NULL}},
}};

static struct PyModuleDef ModuleDef = {{
    PyModuleDef_HEAD_INIT,
    "__triton_adapter_ref_cpu_kernel_launcher",
    NULL,
    -1,
    ModuleMethods,
}};

PyMODINIT_FUNC PyInit___triton_adapter_ref_cpu_kernel_launcher(void) {{
  return PyModule_Create(&ModuleDef);
}}
"""


def _compile_riscv_guest_elf(asm_src: str, signature_items, packed_metadata):
    kernel_name = packed_metadata["kernel_name"]
    cache = get_cache_manager(packed_metadata["hash"])
    launcher_version = packed_metadata.get("qemu_launcher_version", "legacy")
    guest_src = _generate_riscv_guest_src(signature_items, kernel_name, packed_metadata)
    helper_sources = _get_riscv_guest_helper_sources(packed_metadata)
    cache_digest = hashlib.sha256()
    cache_digest.update(launcher_version.encode("utf-8"))
    cache_digest.update(b"\0")
    cache_digest.update(guest_src.encode("utf-8"))
    cache_digest.update(b"\0")
    cache_digest.update(asm_src.encode("utf-8"))
    for helper_path in helper_sources:
        cache_digest.update(b"\0")
        cache_digest.update(helper_path.name.encode("utf-8"))
        cache_digest.update(b"\0")
        cache_digest.update(helper_path.read_bytes())
    filename = (
        f"{kernel_name}_riscv64_qemu_{launcher_version}_"
        f"{cache_digest.hexdigest()[:16]}.elf"
    )
    cache_path = cache.get_file(filename)
    if cache_path is not None:
        return _ensure_executable_guest_elf(cache_path)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        asm_src_path = tmpdir / "kernel.s"
        guest_src_path = tmpdir / "guest_runner.c"
        elf_path = tmpdir / "kernel.elf"
        asm_src_path.write_text(asm_src)
        guest_src_path.write_text(guest_src)
        helper_src_paths = [str(helper_path) for helper_path in helper_sources]

        if packed_metadata.get("debug"):
            dump_manager = get_dump_manager(packed_metadata["hash"])
            dump_manager.put(guest_src, "kernel_riscv_guest_runner.c", binary=False)
            dump_manager.put(asm_src, "kernel_riscv_guest_kernel.s", binary=False)
            for helper_path in helper_sources:
                dump_manager.put(helper_path.read_text(), helper_path.name, binary=False)

        clang_cmd = [
            _get_llvm_path("bin", "clang"),
            *_get_clang_riscv_args(packed_metadata),
            str(guest_src_path),
            str(asm_src_path),
            *helper_src_paths,
            *_get_riscv_guest_link_args(packed_metadata),
            "-o",
            str(elf_path),
        ]
        subprocess.check_call(clang_cmd)
        elf_bytes = elf_path.read_bytes()
        _emit_runtime_artifact(packed_metadata, "kernel.elf", elf_bytes, binary=True)
        objdump_path = _get_llvm_path("bin", "llvm-objdump")
        if os.path.exists(objdump_path):
            disasm = subprocess.check_output([objdump_path, "-d", str(elf_path)], text=True)
            _emit_runtime_artifact(packed_metadata, "kernel.disasm", disasm, binary=False)
        with open(elf_path, "rb") as f:
            return _ensure_executable_guest_elf(cache.put(f.read(), filename, binary=True))


def _materialize_prebuilt_elf(elf_bytes: bytes, packed_metadata):
    cache = get_cache_manager(packed_metadata["hash"])
    launcher_version = packed_metadata.get("qemu_launcher_version", "legacy")
    elf_digest = hashlib.sha256(elf_bytes).hexdigest()[:16]
    filename = (
        f"{packed_metadata['kernel_name']}_prebuilt_riscv64_qemu_"
        f"{launcher_version}_{elf_digest}.elf"
    )
    cache_path = cache.get_file(filename)
    if cache_path is not None:
        return _ensure_executable_guest_elf(cache_path)
    _emit_runtime_artifact(packed_metadata, "kernel.elf", elf_bytes, binary=True)
    return _ensure_executable_guest_elf(cache.put(elf_bytes, filename, binary=True))


def _launch_single_riscv_partition(
    elf_path,
    signature_items,
    packed_metadata,
    partition_args,
    partition_id: int,
    grid_x: int,
    grid_y: int,
    grid_z: int,
):
    qemu_executable = packed_metadata.get("qemu_executable", "qemu-riscv64")
    qemu_sysroot = packed_metadata.get("qemu_sysroot", "")
    qemu_cpu = packed_metadata.get("qemu_cpu", "")
    qemu_stack_size = int(packed_metadata.get("qemu_stack_size", 0) or 0)
    keep_success_artifacts = _env_flag_enabled("TRITON_QEMU_SAVE_SUCCESS_ARTIFACTS")

    ptr_paths = []
    staged_tensors = []
    meta_words = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        meta_path = tmpdir / "meta.bin"

        for arg_index, ((_, ty), arg) in enumerate(zip(signature_items, partition_args)):
            if ty.startswith("*"):
                ptr_path = tmpdir / f"partition{partition_id}_arg{arg_index}.bin"
                if arg is None:
                    ptr_path.write_bytes(b"")
                    ptr_paths.append(str(ptr_path))
                    meta_words.extend([0, 0])
                    continue
                if not isinstance(arg, torch.Tensor):
                    raise TypeError(
                        f"RISCV CPU backend currently expects tensor arguments for pointer parameter {arg_index}"
                    )
                host_tensor = _write_tensor_bytes(ptr_path, arg)
                staged_tensors.append((arg, host_tensor, ptr_path))
                ptr_paths.append(str(ptr_path))
                meta_words.extend([host_tensor.numel() * host_tensor.element_size(), 0])
            else:
                meta_words.extend([0, _scalar_arg_bits(arg, ty)])

        meta_path.write_bytes(struct.pack("<" + "QQ" * len(signature_items), *meta_words))

        cmd = [qemu_executable]
        if qemu_cpu:
            cmd += ["-cpu", qemu_cpu]
        if qemu_sysroot:
            cmd += ["-L", qemu_sysroot]
        cmd += [elf_path, str(meta_path), str(grid_x), str(grid_y), str(grid_z), *ptr_paths]
        env = os.environ.copy()
        if qemu_stack_size > 0 and "QEMU_STACK_SIZE" not in env:
            env["QEMU_STACK_SIZE"] = str(qemu_stack_size)
        result = subprocess.run(cmd, capture_output=True, text=True, env=env)
        _emit_qemu_partition_execution_log(
            packed_metadata,
            partition_id,
            cmd,
            elf_path,
            grid_x,
            grid_y,
            grid_z,
            qemu_stack_size,
            result,
        )
        if result.returncode != 0:
            debug_prefix = f"partition{partition_id}_qemu"
            _emit_qemu_partition_debug_artifacts(
                packed_metadata, debug_prefix, cmd, meta_path, ptr_paths, result.stdout, result.stderr
            )
            raise subprocess.CalledProcessError(
                result.returncode, cmd, output=result.stdout, stderr=result.stderr
            )

        if keep_success_artifacts:
            debug_prefix = f"partition{partition_id}_qemu_success"
            _emit_qemu_partition_debug_artifacts(
                packed_metadata, debug_prefix, cmd, meta_path, ptr_paths, result.stdout, result.stderr
            )

        for original, host_tensor, ptr_path in staged_tensors:
            _read_tensor_bytes(ptr_path, original, host_tensor)


def make_riscv_qemu_launcher(signature_items, kernel_name):
    def launch(gridX, gridY, gridZ, stream, cu_function,
               packed_metadata, launch_metadata,
               launch_enter_hook, launch_exit_hook,
               *args):
        if isinstance(cu_function, bytes):
            elf_path = _materialize_prebuilt_elf(cu_function, packed_metadata)
        else:
            asm_src = _normalize_asm_source(cu_function)
            elf_path = _compile_riscv_guest_elf(asm_src, signature_items, packed_metadata)
        partition_count = packed_metadata.get("qemu_partition_workers", 1)
        dependencies = []
        linkages = []
        try:
            partition_count = _resolve_partition_worker_count(packed_metadata)
            raw_dependencies = _parse_partition_metadata_json(
                packed_metadata.get("qemu_partition_dependencies_json", ""),
                [],
                field_name="qemu_partition_dependencies_json",
            )
            raw_linkages = _parse_partition_metadata_json(
                packed_metadata.get("qemu_partition_linkages_json", ""),
                [],
                field_name="qemu_partition_linkages_json",
            )
            if partition_count == 1:
                _launch_single_riscv_partition(
                    elf_path, signature_items, packed_metadata, args, 0, gridX, gridY, gridZ
                )
                return
            dependencies = _normalize_partition_dependencies(raw_dependencies)
            linkages = _normalize_partition_linkages(raw_linkages)
            partition_args_by_id, partition_plan = _build_partition_execution_plan(
                signature_items, args, packed_metadata, gridX, gridY, gridZ
            )
            waves = _build_partition_waves(partition_count, dependencies)
            partition_plan["dependencies"] = dependencies
            partition_plan["linkages"] = linkages
            for worker in partition_plan["workers"]:
                partition_id = int(worker["partition_id"])
                worker["dependencies"] = [
                    int(producer)
                    for producer, consumer in dependencies
                    if int(consumer) == partition_id
                ]
                worker["linkages"] = [
                    linkage
                    for linkage in linkages
                    if int(linkage["producer_partition"]) == partition_id
                    or int(linkage["consumer_partition"]) == partition_id
                ]
            _validate_partition_linkages(partition_args_by_id, linkages, waves)
            _emit_runtime_artifact(
                packed_metadata,
                "partition_plan.json",
                json.dumps(partition_plan, indent=2),
                binary=False,
            )
            completed_partitions = set()
            for wave in waves:
                _apply_partition_linkages(
                    partition_args_by_id, linkages, completed_partitions, wave
                )
                with ThreadPoolExecutor(max_workers=len(wave)) as executor:
                    futures = [
                        executor.submit(
                            _launch_single_riscv_partition,
                            elf_path,
                            signature_items,
                            packed_metadata,
                            partition_args_by_id[partition_id],
                            partition_id,
                            partition_plan["workers"][partition_id]["launch_grid"][0],
                            partition_plan["workers"][partition_id]["launch_grid"][1],
                            partition_plan["workers"][partition_id]["launch_grid"][2],
                        )
                        for partition_id in wave
                    ]
                    for future in futures:
                        future.result()
                completed_partitions.update(wave)
        except PartitionRejectionError as error:
            _emit_partition_rejection_artifact(
                packed_metadata, error, partition_count, dependencies, linkages
            )
            raise RuntimeError(str(error)) from error

    return launch

def compile_module(launcher_src):
    # This function was renamed and made public in Python 3.10
    if hasattr(sysconfig, 'get_default_scheme'):
        scheme = sysconfig.get_default_scheme()
    else:
        scheme = sysconfig._get_default_scheme()
    # 'posix_local' is a custom scheme on Debian. However, starting Python 3.10, the default install
    # path changes to include 'local'. This change is required to use triton with system-wide python.
    if scheme == 'posix_local':
        scheme = 'posix_prefix'
    py_include_dir = sysconfig.get_paths(scheme=scheme)["include"]

    def launch(gridX, gridY, gridZ, stream, cu_function,
               packed_metadata, launch_metadata,
               launch_enter_hook, launch_exit_hook,
               *args):
        kernel_name = packed_metadata["kernel_name"]
        cache = get_cache_manager(packed_metadata["hash"])
        filename = f"{kernel_name}_cpu_launcher.so"
        cache_path = cache.get_file(filename)
        if cache_path is None:
            asm_src = cu_function
            with tempfile.TemporaryDirectory() as tmpdir:
                asm_src_path = os.path.join(tmpdir, "kernel.s")
                launcher_src_path = os.path.join(tmpdir, "main.cxx")
                if packed_metadata["debug"]:
                    dump_manager = get_dump_manager(packed_metadata["hash"])
                    dump_manager.put(launcher_src, "kernel_cpu_launcher.cxx", binary=False)
                so_path = os.path.join(tmpdir, "kernel.so")
                if isinstance(asm_src, bytes):
                    Path(asm_src_path).write_bytes(asm_src)
                else:
                    Path(asm_src_path).write_text(asm_src)
                Path(launcher_src_path).write_text(launcher_src)
                # Compile it together.
                subprocess.check_call([_get_llvm_path("bin", "clang++"), launcher_src_path, asm_src_path, f"-I{py_include_dir}", f"-I{Path(__file__).resolve().parent}", "-shared", "-fPIC", "-o", so_path])

                with open(so_path, "rb") as f:
                    cache_path = cache.put(f.read(), filename, binary=True)
    
        # Load and launch the compiled kernel.
        spec = importlib.util.spec_from_file_location("__triton_adapter_ref_cpu_kernel_launcher", cache_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.launch(gridX, gridY, gridZ, launch_enter_hook, launch_exit_hook, packed_metadata, *args)
    
    return launch
