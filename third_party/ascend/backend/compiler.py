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

import ctypes
import functools
import hashlib
import glob
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, Optional, Tuple, Union

from triton._C.libtriton import ir, passes, ascend
from triton.backends.ascend.utils import (
    _check_bishengir_api_change,
    _check_bishengir_able_save_ir,
    _check_bishengir_is_regbased,
    _get_ascendnpu_ir_hivm_tool_path,
    _get_bishengir_opt_path,
    _enable_unpublished_feature,
    _enable_print_ub_bits,
    _enable_dump_memory_info,
    _get_kernel_target,
    _get_llvm_path,
    _get_mlir_path,
    _get_npucompiler_path,
    _get_triton_adapter_opt_path,
    _is_ascend_sanitizer_enabled,
    _is_debug_line_info_disabled,
    _is_auto_map_parallel_blocks_enabled,
    downgrade_llir,
    force_disable_ffts,
)
from triton.backends.ascend.driver import (
    NPUUtils
)
from triton.backends.compiler import (
    AttrsDescriptor,
    BaseBackend,
    GPUTarget,
    register_descriptor,
)
from triton.runtime import driver
from triton.runtime.cache import get_dump_manager
from triton.tools.get_ascend_devices import is_compile_on_910_95


# TODO: materialize the concrete min shape
def min_dot_size(target: GPUTarget):
    return lambda lhsType, rhsType: (1, 1, 1)


DEFAULT_RISCV_TARGET_TRIPLE = "riscv64-unknown-linux-gnu"
DEFAULT_RISCV_TARGET_CPU = "generic-rv64"
DEFAULT_RISCV_TARGET_FEATURES = "+m,+a,+f,+d,+c,+v,+zvl128b,+zfh,+zvfh"
DEFAULT_RISCV_TARGET_ABI = "lp64d"
DEFAULT_RISCV_DATA_LAYOUT = "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128"
DEFAULT_RISCV_QEMU_STACK_SIZE = 32 * 1024 * 1024
_DUMPED_RISCV_CODEGEN_ARTIFACTS = set()


def _riscv_march_from_target_features(target_features: str) -> str:
    if not target_features:
        return "rv64gcv_zvl128b_zfh_zvfh"

    enabled_features = {}
    feature_order = []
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


def _get_cpu_target_options(opt):
    target_triple = getattr(opt, "target_triple", "")
    target_cpu = getattr(opt, "target_cpu", "")
    target_features = getattr(opt, "target_features", "")
    target_abi = getattr(opt, "target_abi", "")
    target_sysroot = getattr(opt, "target_sysroot", "")
    return {
        "triple": target_triple,
        "cpu": target_cpu,
        "features": target_features,
        "abi": target_abi,
        "sysroot": target_sysroot,
    }


def _is_riscv_target(opt):
    target = _get_cpu_target_options(opt)
    return target["triple"].startswith("riscv64")


def _llc_target_args(opt):
    target = _get_cpu_target_options(opt)
    args = []
    if target["triple"]:
        args += ["-mtriple", target["triple"]]
    if target["cpu"]:
        args += ["-mcpu", target["cpu"]]
    if target["features"]:
        args += [f"-mattr={target['features']}"]
    if target["abi"]:
        args += [f"-target-abi={target['abi']}"]
    return args


def _get_artifact_dir(metadata, opt):
    emit_artifacts_dir = getattr(opt, "emit_artifacts_dir", "")
    if not emit_artifacts_dir:
        return None
    artifact_dir = Path(emit_artifacts_dir) / metadata["hash"]
    artifact_dir.mkdir(parents=True, exist_ok=True)
    return artifact_dir


def _env_flag_enabled(name: str) -> bool:
    return os.getenv(name, "").strip().lower() not in ("", "0", "false", "no")


def _maybe_dump_riscv_codegen_artifact(opt, name: str, content: Union[str, bytes], out_path: Optional[Path]):
    if not _is_riscv_target(opt) or not isinstance(content, str):
        return
    dump_env = {
        "kernel.hivm.mlir": "TRITON_RISCV_DUMP_HIVM_IR",
        "kernel.ll": "TRITON_RISCV_DUMP_LLVM_IR",
        "kernel.s": "TRITON_RISCV_DUMP_ASM",
    }.get(name)
    if dump_env is None or not _env_flag_enabled(dump_env):
        return

    path_label = str(out_path) if out_path is not None else "<not written to artifacts>"
    dump_key = (name, path_label)
    if dump_key in _DUMPED_RISCV_CODEGEN_ARTIFACTS:
        return
    _DUMPED_RISCV_CODEGEN_ARTIFACTS.add(dump_key)
    print(f"\n===== BEGIN {name} ({path_label}) =====", flush=True)
    print(content, end="" if content.endswith("\n") else "\n", flush=True)
    print(f"===== END {name} ({path_label}) =====\n", flush=True)


def _emit_artifact(metadata, opt, name: str, content: Union[str, bytes]):
    artifact_dir = _get_artifact_dir(metadata, opt)
    out_path = None
    if artifact_dir is None:
        _maybe_dump_riscv_codegen_artifact(opt, name, content, out_path)
        return
    out_path = artifact_dir / name
    if isinstance(content, bytes):
        out_path.write_bytes(content)
    else:
        out_path.write_text(content)
    _maybe_dump_riscv_codegen_artifact(opt, name, content, out_path)


def _split_top_level_args(arg_text: str):
    parts = []
    current = []
    depth = {"(": 0, "[": 0, "{": 0, "<": 0}
    open_to_close = {"(": ")", "[": "]", "{": "}", "<": ">"}
    close_to_open = {value: key for key, value in open_to_close.items()}
    for ch in arg_text:
        if ch == "," and not any(depth.values()):
            part = "".join(current).strip()
            if part:
                parts.append(part)
            current = []
            continue
        current.append(ch)
        if ch in open_to_close:
            depth[ch] += 1
        elif ch in close_to_open:
            opener = close_to_open[ch]
            if depth[opener] > 0:
                depth[opener] -= 1
    tail = "".join(current).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_mlir_func_args(module_text: str):
    match = re.search(r"func\.func\s+@\w+\((.*?)\)\s*attributes", module_text, re.S)
    if match is None:
        return []

    parsed_args = []
    for raw_arg in _split_top_level_args(match.group(1)):
        if ":" not in raw_arg:
            continue
        _, raw_rest = raw_arg.split(":", 1)
        rest = raw_rest.strip()
        attrs = ""
        attrs_match = re.search(r"\{([^{}]*)\}", rest)
        if attrs_match is not None:
            attrs = attrs_match.group(1)
            type_text = rest[:attrs_match.start()].strip()
        else:
            type_text = rest
        type_text = re.sub(r"\s+loc\(.*\)$", "", type_text).strip()
        parsed_args.append({"raw": raw_arg, "type": type_text, "attrs": attrs})
    return parsed_args


def _normalize_pointer_elem_type(elem_type: str) -> str:
    return {
        "f16": "fp16",
        "f32": "fp32",
        "f64": "fp64",
    }.get(elem_type, elem_type)


def _extract_memref_elem_type(type_text: str):
    match = re.search(r"memref<\?x([^>,]+)", type_text)
    if match is None:
        return None
    return _normalize_pointer_elem_type(match.group(1))


def _extract_hacc_arg_type(attrs: str):
    match = re.search(r"hacc\.arg_type\s*=\s*#hacc\.arg_type<([^>]+)>", attrs)
    if match is None:
        return ""
    return match.group(1)


def _record_riscv_qemu_launcher_abi(ttadapter: str, metadata: dict):
    target_triple = metadata.get("target_triple", DEFAULT_RISCV_TARGET_TRIPLE)
    if not target_triple.startswith("riscv64"):
        return

    parsed_args = _parse_mlir_func_args(ttadapter)
    if not parsed_args:
        return

    args = [arg["raw"] for arg in parsed_args]
    trailing_launch_args = 0
    if len(args) >= 6 and all(re.search(r":\s*i32(?:\s|\{|$)", arg) for arg in args[-6:]):
        trailing_launch_args = 6

    regular_args = args[:-trailing_launch_args] if trailing_launch_args else args
    memref_args = [arg for arg in regular_args if ": memref<" in arg]
    pointer_arg_items = [
        (arg_index, ty)
        for arg_index, ty in enumerate(metadata.get("signature", {}).values())
        if isinstance(ty, str) and ty.startswith("*")
    ]
    pointer_arg_count = len(pointer_arg_items)
    hidden_memrefs = max(0, len(memref_args) - pointer_arg_count)
    visible_memref_args = memref_args[hidden_memrefs:]
    remaining_pointer_items = list(pointer_arg_items)
    pointer_arg_order = []

    for arg in visible_memref_args:
        match = re.search(r"memref<\?x([^>,]+)", arg)
        if match is None:
            pointer_arg_order = []
            break
        elem_type = _normalize_pointer_elem_type(match.group(1))
        match_idx = next(
            (
                item_idx
                for item_idx, (_, pointer_ty) in enumerate(remaining_pointer_items)
                if _normalize_pointer_elem_type(pointer_ty[1:]) == elem_type
            ),
            None,
        )
        if match_idx is None:
            pointer_arg_order = []
            break
        pointer_arg_index, _ = remaining_pointer_items.pop(match_idx)
        pointer_arg_order.append(pointer_arg_index)
    if len(pointer_arg_order) != pointer_arg_count:
        pointer_arg_order = []

    metadata["qemu_total_memref_args"] = len(memref_args)
    metadata["qemu_hidden_memref_args"] = hidden_memrefs
    metadata["qemu_visible_tensor_args"] = pointer_arg_count
    metadata["qemu_pointer_arg_order"] = pointer_arg_order
    metadata["qemu_scalar_args"] = len(regular_args) - len(memref_args)
    metadata["qemu_trailing_launch_args"] = trailing_launch_args
    metadata["qemu_launch_arg_layout"] = (
        "program_num_program_id" if trailing_launch_args == 6 else ""
    )


def _record_riscv_explicit_hivm_launcher_abi(ttadapter: str, hivm: str, metadata: dict):
    target_triple = metadata.get("target_triple", DEFAULT_RISCV_TARGET_TRIPLE)
    if not target_triple.startswith("riscv64"):
        return

    hivm_args = _parse_mlir_func_args(hivm)
    if not hivm_args:
        return

    signature_items = list(metadata.get("signature", {}).items())
    pointer_items = [
        (arg_index, ty)
        for arg_index, (_, ty) in enumerate(signature_items)
        if isinstance(ty, str) and ty.startswith("*")
    ]
    scalar_items = [
        (arg_index, ty)
        for arg_index, (_, ty) in enumerate(signature_items)
        if not (isinstance(ty, str) and ty.startswith("*"))
    ]
    if len(hivm_args) < 3:
        return

    trailing_grid_args = hivm_args[-3:]
    if not all(arg["type"] == "i32" for arg in trailing_grid_args):
        return

    remaining_pointer_items = list(pointer_items)
    remaining_scalar_indices = [arg_index for arg_index, _ in scalar_items]
    abi_args = []
    hidden_memref_count = 0
    launch_arg_count = len(trailing_grid_args)

    for arg_position, arg in enumerate(hivm_args):
        arg_type = arg["type"]
        arg_attrs = arg["attrs"]
        hacc_arg_type = _extract_hacc_arg_type(arg_attrs)

        if arg_position >= len(hivm_args) - launch_arg_count:
            abi_args.append({"kind": "launch", "type": arg_type})
            continue

        if arg_type.startswith("memref<"):
            if hacc_arg_type in ("sync_block_lock", "workspace"):
                abi_args.append({"kind": "hidden_memref", "tag": hacc_arg_type})
                hidden_memref_count += 1
                continue
            elem_type = _extract_memref_elem_type(arg_type)
            if elem_type is None:
                return
            match_idx = next(
                (
                    item_idx
                    for item_idx, (_, pointer_ty) in enumerate(remaining_pointer_items)
                    if _normalize_pointer_elem_type(pointer_ty[1:]) == elem_type
                ),
                None,
            )
            if match_idx is None:
                return
            arg_index, _ = remaining_pointer_items.pop(match_idx)
            abi_args.append({"kind": "visible_memref", "arg_index": arg_index})
            continue

        if hacc_arg_type == "ffts_base_address" and arg_type == "i64":
            abi_args.append({"kind": "special", "tag": hacc_arg_type, "type": arg_type})
            continue

        if not remaining_scalar_indices:
            return
        abi_args.append(
            {
                "kind": "user_scalar",
                "arg_index": remaining_scalar_indices.pop(0),
                "type": arg_type,
            }
        )

    if launch_arg_count != 3:
        return

    metadata["qemu_explicit_abi_args"] = abi_args
    metadata["qemu_total_memref_args"] = hidden_memref_count + len(
        [arg for arg in abi_args if arg["kind"] == "visible_memref"]
    )
    metadata["qemu_hidden_memref_args"] = hidden_memref_count
    metadata["qemu_visible_tensor_args"] = len(
        [arg for arg in abi_args if arg["kind"] == "visible_memref"]
    )
    metadata["qemu_pointer_arg_order"] = [
        arg["arg_index"] for arg in abi_args if arg["kind"] == "visible_memref"
    ]
    metadata["qemu_scalar_args"] = len(
        [arg for arg in abi_args if arg["kind"] == "user_scalar"]
    )
    metadata["qemu_trailing_launch_args"] = launch_arg_count
    metadata["qemu_launch_arg_layout"] = "explicit_hivm_grid_only"
    metadata["qemu_launcher_version"] = "explicit-hivm-abi-v18"


def make_ttir(mod, metadata, opt):
    if "hash" not in metadata:
        metadata["hash"] = hashlib.sha256(f"{mod}-{metadata}".encode()).hexdigest()
    # the same optimize pass for triton-ir as all other backends
    pm = ir.pass_manager(mod.context)
    pm.enable_debug()
    passes.common.add_inliner(pm)
    passes.ttir.add_combine(pm)
    passes.common.add_canonicalizer(pm)
    passes.ttir.add_reorder_broadcast(pm)
    passes.common.add_cse(pm)
    passes.common.add_licm(pm)
    passes.common.add_symbol_dce(pm)
    passes.ttir.add_loop_unroll(pm)
    pm.run(mod)
    if opt.debug:
        dump_manager = get_dump_manager(metadata["hash"])
        print(f"Dumping intermediate results to {dump_manager.cache_dir}")
        dump_manager.put(str(mod), "kernel.ttir.mlir", binary=False)
    _emit_artifact(metadata, opt, "kernel.ttir.mlir", str(mod))

    return mod


def ttir_to_hivm(mod, metadata, opt):
    pm = ir.pass_manager(mod.context)
    pm.enable_debug()
    enable_mask_fallback_conversion = metadata["enable_mask_fallback_conversion"]
    optimize_dynamic_offset = metadata["optimize_dynamic_offset"]
    auto_blockify_size = metadata["auto_blockify_size"]
    compile_on_910_95 = metadata["compile_on_910_95"]
    force_simt_template = metadata["force_simt_template"]
    if not _is_auto_map_parallel_blocks_enabled():
        auto_blockify_size = 1
    ascend.passes.ttir.add_auto_blockify(pm, auto_blockify_size)
    ascend.passes.ttir.add_triton_to_structure(
        pm,
        enable_mask_fallback_conversion,
        optimize_dynamic_offset
    )
    ascend.passes.ttir.add_discrete_mask_access_conversion(
        pm,
        compile_on_910_95,
        force_simt_template
    )
    ascend.passes.ttir.add_triton_to_annotation(pm)
    ascend.passes.ttir.add_triton_to_unstructure(
        pm,
        compile_on_910_95,
        force_simt_template
    )
    ascend.passes.ttir.add_triton_to_hivm(pm)
    pm.run(mod)
    hivm_code = str(mod)
    if opt.debug:
        dump_manager = get_dump_manager(metadata["hash"])
        dump_manager.put(hivm_code, "kernel.hivm.mlir", binary=False)
    _emit_artifact(metadata, opt, "kernel.hivm.mlir", hivm_code)
    return hivm_code


def ttir_to_linalg(mod, metadata, opt, *, named_ops=False):
    # use triton_adapter to lower Triton-MLIR to linalg
    # Get Triton-MLIR as string
    ttir_code = str(mod)
    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = os.path.join(tmpdir, "kernel.ttir.mlir")
        dst_path = os.path.join(tmpdir, "kernel.ttadapter.mlir")
        Path(src_path).write_text(ttir_code)
        triton_adapter_opt_path = _get_triton_adapter_opt_path()

        enable_nd2nz_on_vector = metadata["enable_nd2nz_on_vector"]
        enable_select_analysis = metadata["enable_select_analysis"]
        compile_on_910_95 = metadata["compile_on_910_95"]
        force_simt_template = metadata["force_simt_template"]
        enable_mask_fallback_conversion = metadata["enable_mask_fallback_conversion"]
        optimize_dynamic_offset = metadata["optimize_dynamic_offset"]
        auto_blockify_size = metadata["auto_blockify_size"]
        if not _is_auto_map_parallel_blocks_enabled():
            auto_blockify_size = 1
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        ascend.passes.ttir.add_auto_blockify(
            pm,
            auto_blockify_size
        )
        if (metadata["add_auto_scheduling"]):
            ascend.passes.ttir.add_dag_sync(pm)
            ascend.passes.ttir.add_dag_scope(pm)
            passes.common.add_cse(pm)
            passes.common.add_canonicalizer(pm)
            ascend.passes.ttir.add_dag_ssbuffer(pm)
            passes.common.add_cse(pm)
            passes.common.add_canonicalizer(pm)

        ascend.passes.ttir.add_triton_to_structure(
            pm,
            enable_mask_fallback_conversion,
            optimize_dynamic_offset
        )
        ascend.passes.ttir.add_discrete_mask_access_conversion(
            pm,
            compile_on_910_95,
            force_simt_template
        )
        ascend.passes.ttir.add_triton_to_annotation(pm)
        ascend.passes.ttir.add_triton_to_unstructure(
            pm,
            compile_on_910_95,
            force_simt_template
        )
        ascend.passes.ttir.add_triton_to_hivm(pm)
        ascend.passes.ttir.add_triton_to_hfusion(pm)
        ascend.passes.ttir.add_triton_to_llvm(pm)
        ascend.passes.ttir.add_bubble_up_operation(pm)
        ascend.passes.ttir.add_triton_to_structure(
            pm,
            enable_mask_fallback_conversion,
            optimize_dynamic_offset
        )
        ascend.passes.ttir.add_triton_to_linalg(
            pm,
            False,
            named_ops,
            enable_nd2nz_on_vector,
            enable_select_analysis,
            compile_on_910_95
        )
        pm.run(mod)

        _record_riscv_qemu_launcher_abi(str(mod), metadata)
        if opt.debug:
            dump_manager = get_dump_manager(metadata["hash"])
            dump_manager.put(str(mod), "kernel.ttadapter.mlir", binary=False)

        return str(mod)


def linalg_to_llir(linalg: str, metadata, opt):
    with tempfile.TemporaryDirectory() as tmpdir:
        ttadapter_path = os.path.join(tmpdir, "kernel.ttadapter.mlir")
        llmlir_path = os.path.join(tmpdir, "kernel.llir.mlir")
        llir_path = os.path.join(tmpdir, "kernel.ll")
        Path(ttadapter_path).write_text(linalg)
        _emit_artifact(metadata, opt, "kernel.ttadapter.mlir", linalg)
        mlir_opt_path = _get_mlir_path("bin", "mlir-opt")
        # TritonAdapter-MLIR to LLVM-MLIR
        subprocess.check_call(
            [
                mlir_opt_path,
                ttadapter_path,
                "--convert-linalg-to-affine-loops",
                "--eliminate-empty-tensors",
                "--empty-tensor-to-alloc-tensor",
                "--one-shot-bufferize=allow-return-allocs-from-loops=true",
                "--lower-affine",
                "--convert-linalg-to-loops",
                "--convert-scf-to-cf",
                "--convert-cf-to-llvm",
                "--convert-arith-to-llvm",
                "--convert-math-to-llvm",
                "--convert-complex-to-llvm",
                "--convert-vector-to-llvm",
                "--convert-index-to-llvm",
                "--memref-expand",
                "--expand-strided-metadata",
                "--finalize-memref-to-llvm",
                "--convert-func-to-llvm",
                # Lowering memrefs creates more affine.apply ops.
                # Lowering these affine ops again creates further arith ops,
                # so we have to run these two passes again here.
                "--lower-affine",
                "--convert-arith-to-llvm",
                # Remove all unrealized casts created
                "--reconcile-unrealized-casts",
                "-o",
                llmlir_path,
            ]
        )
        if opt.debug:
            dump_manager = get_dump_manager(metadata["hash"])
            dump_manager.put(
                Path(llmlir_path).read_text(), "kernel.llir.mlir", binary=False
            )
        _emit_artifact(metadata, opt, "kernel.llir.mlir", Path(llmlir_path).read_text())
        _emit_artifact(metadata, opt, "kernel.llvm.mlir", Path(llmlir_path).read_text())

        # LLVM-MLIR to LLVM-IR
        mlir_translate_path = _get_mlir_path("bin", "mlir-translate")
        subprocess.check_call(
            [mlir_translate_path, llmlir_path, "--mlir-to-llvmir", "-o", llir_path]
        )
        if opt.debug:
            dump_manager = get_dump_manager(metadata["hash"])
            dump_manager.put(Path(llir_path).read_text(), "kernel.ll", binary=False)
        _emit_artifact(metadata, opt, "kernel.ll", Path(llir_path).read_text())

        return Path(llir_path).read_text()


def ttadapter_to_hivm(linalg: str, metadata, opt):
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        ttadapter_path = tmpdir / "kernel.ttadapter.mlir"
        lower_hfusion_path = tmpdir / "kernel.lower_hfusion.mlir"
        hivm_path = tmpdir / "kernel.hivm.mlir"
        bishengir_opt_path = _get_bishengir_opt_path()
        ttadapter_path.write_text(linalg)
        _emit_artifact(metadata, opt, "kernel.ttadapter.mlir", linalg)
        subprocess.check_call(
            [
                bishengir_opt_path,
                str(ttadapter_path),
                "--lower-hfusion-pipeline=enable-triton-kernel-compile=true",
                "-o",
                str(lower_hfusion_path),
            ]
        )
        subprocess.check_call(
            [
                bishengir_opt_path,
                str(lower_hfusion_path),
                "--convert-to-hivm-pipeline=enable-triton-kernel-compile=true",
                "-o",
                str(hivm_path),
            ]
        )
        hivm = hivm_path.read_text()
        _record_riscv_explicit_hivm_launcher_abi(linalg, hivm, metadata)
        _emit_artifact(metadata, opt, "kernel.hivm.mlir", hivm)
        if opt.debug:
            dump_manager = get_dump_manager(metadata["hash"])
            dump_manager.put(lower_hfusion_path.read_text(), "kernel.lower_hfusion.mlir", binary=False)
            dump_manager.put(hivm, "kernel.hivm.mlir", binary=False)
        return hivm


def hivm_to_llvmmlir(hivm: str, metadata, opt):
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        hivm_path = tmpdir / "kernel.hivm.mlir"
        llvm_mlir_path = tmpdir / "kernel.llvm.mlir"
        llvm_ll_path = tmpdir / "kernel.ll"
        hivm_path.write_text(hivm)
        tool_path = _get_ascendnpu_ir_hivm_tool_path()
        bishengir_opt_path = _get_bishengir_opt_path()
        mlir_translate_path = _get_mlir_path("bin", "mlir-translate")
        target = _get_cpu_target_options(opt)
        data_layout = getattr(opt, "target_data_layout", "")
        subprocess.check_call(
            [
                "python3",
                tool_path,
                "--input",
                str(hivm_path),
                "--output-llvm-mlir",
                str(llvm_mlir_path),
                "--output-llvm-ir",
                str(llvm_ll_path),
                "--wrapper-name",
                "",
                "--target-triple",
                target["triple"],
                "--data-layout",
                data_layout,
                "--target-cpu",
                target["cpu"],
                "--target-features",
                target["features"],
                "--riscv-vectorize-width",
                str(max(0, int(getattr(opt, "riscv_vectorize_width", 0)))),
                "--target-abi",
                target["abi"],
                "--bishengir-opt",
                bishengir_opt_path,
                "--mlir-translate",
                mlir_translate_path,
            ]
        )
        llvm_mlir = llvm_mlir_path.read_text()
        _emit_artifact(metadata, opt, "kernel.llvm.mlir", llvm_mlir)
        _emit_artifact(metadata, opt, "kernel.ll", llvm_ll_path.read_text())
        if opt.debug:
            dump_manager = get_dump_manager(metadata["hash"])
            dump_manager.put(llvm_mlir, "kernel.llvm.mlir", binary=False)
            dump_manager.put(llvm_ll_path.read_text(), "kernel.ll", binary=False)
        return llvm_mlir


def hivm_to_llir(hivm: str, metadata, opt):
    return llvmmlir_to_llir(hivm_to_llvmmlir(hivm, metadata, opt), metadata, opt)


def llvmmlir_to_llir(llvm_mlir: str, metadata, opt):
    with tempfile.TemporaryDirectory() as tmpdir:
        llvm_mlir_path = Path(tmpdir) / "kernel.llvm.mlir"
        llir_path = Path(tmpdir) / "kernel.ll"
        llvm_mlir_path.write_text(llvm_mlir)
        mlir_translate_path = _get_mlir_path("bin", "mlir-translate")
        subprocess.check_call(
            [
                mlir_translate_path,
                "--allow-unregistered-dialect",
                str(llvm_mlir_path),
                "--mlir-to-llvmir",
                "-o",
                str(llir_path),
            ]
        )
        llir = llir_path.read_text()
        _emit_artifact(metadata, opt, "kernel.ll", llir)
        return llir


def llir_to_cpuasm(llir: str, metadata, opt):
    # add metadata at final stage
    # Note: Compiled Kernel requires to estimate size of shared memory to occupy
    # Currently, CPU backend requires no limit on shared memory size
    metadata["shared"] = 1
    # We can get a function name (C naming) from
    # LLVM-IR by getting the first "define void @".
    fn_name = llir.split("define void @")[1].split("(")[0].strip()
    metadata["kernel_name"] = fn_name
    metadata["name"] = fn_name + " cpu"
    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = os.path.join(tmpdir, "kernel.ll")
        linked_path = os.path.join(tmpdir, "kernel_linked.ll")
        dst_path = os.path.join(tmpdir, "kernel.s")
        obj_path = os.path.join(tmpdir, "kernel.o")

        llir = downgrade_llir(llir)
        if opt.debug:
            dump_manager = get_dump_manager(metadata["hash"])
            dump_manager.put(llir, "kernel_downgrade.ll", binary=False)
        _emit_artifact(metadata, opt, "kernel_downgrade.ll", llir)

        Path(src_path).write_text(llir)

        linker_path = _get_llvm_path("bin", "llvm-link")
        if _is_riscv_target(opt):
            link_inputs = [src_path]
        else:
            libclc_path = _get_llvm_path("lib", "clc", "libspirv-aarch64--.bc")
            link_inputs = [src_path, libclc_path]
        subprocess.check_call(
            [
                linker_path,
                *link_inputs,
                "--only-needed",
                "-S",
                "-o",
                linked_path,
            ]
        )
        if opt.debug:
            dump_manager = get_dump_manager(metadata["hash"])
            dump_manager.put(
                Path(linked_path).read_text(), "kernel_linked.ll", binary=False
            )
        _emit_artifact(metadata, opt, "kernel_linked.ll", Path(linked_path).read_text())

        llc_path = _get_llvm_path("bin", "llc")
        llc_args = _llc_target_args(opt)
        if _is_riscv_target(opt):
            subprocess.check_call([llc_path, *llc_args, "-filetype=obj", linked_path, "-o", obj_path])
            _emit_artifact(metadata, opt, "kernel.o", Path(obj_path).read_bytes())
        subprocess.check_call([llc_path, *llc_args, linked_path, "-o", dst_path])
        if opt.debug:
            dump_manager = get_dump_manager(metadata["hash"])
            dump_manager.put(Path(dst_path).read_text(), "kernel.s", binary=False)
        _emit_artifact(metadata, opt, "kernel.s", Path(dst_path).read_text())

        # Actually it's text-format assembly.  Use read_text().
        return Path(dst_path).read_text()


def cpuasm_to_cpuelf(cpuasm: str, metadata, opt):
    from triton.backends.ascend.cpu_driver import (
        _generate_riscv_guest_src,
        _get_clang_riscv_args,
        _get_riscv_guest_helper_sources,
        _get_riscv_guest_link_args,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        asm_src_path = tmpdir / "kernel.s"
        guest_src_path = tmpdir / "guest_runner.c"
        elf_path = tmpdir / "kernel.elf"
        asm_src_path.write_text(cpuasm)
        signature_items = list(metadata["signature"].items())
        packed_metadata = {
            "hash": metadata["hash"],
            "emit_artifacts_dir": getattr(opt, "emit_artifacts_dir", ""),
            "target_features": getattr(opt, "target_features", ""),
            "riscv_vectorize_width": int(getattr(opt, "riscv_vectorize_width", 0)),
            "target_abi": getattr(opt, "target_abi", ""),
            "target_sysroot": getattr(opt, "target_sysroot", ""),
            "clang_march": _riscv_march_from_target_features(
                getattr(opt, "target_features", "")
            ),
            "qemu_total_memref_args": metadata.get("qemu_total_memref_args", 0),
            "qemu_hidden_memref_args": metadata.get("qemu_hidden_memref_args", 0),
            "qemu_pointer_arg_order": metadata.get("qemu_pointer_arg_order", []),
            "qemu_visible_tensor_args": metadata.get("qemu_visible_tensor_args", 0),
            "qemu_scalar_args": metadata.get("qemu_scalar_args", 0),
            "qemu_trailing_launch_args": metadata.get("qemu_trailing_launch_args", 0),
            "qemu_launch_arg_layout": metadata.get("qemu_launch_arg_layout", ""),
            "qemu_explicit_abi_args": metadata.get("qemu_explicit_abi_args", []),
            "qemu_launcher_version": metadata.get("qemu_launcher_version", "ttadapter-abi-v2"),
        }
        guest_src = _generate_riscv_guest_src(
            signature_items, metadata["kernel_name"], packed_metadata
        )
        guest_src_path.write_text(guest_src)
        helper_sources = _get_riscv_guest_helper_sources(packed_metadata)
        clang_cmd = [
            _get_llvm_path("bin", "clang"),
            *_get_clang_riscv_args(packed_metadata),
            str(guest_src_path),
            str(asm_src_path),
            *[str(helper_path) for helper_path in helper_sources],
            *_get_riscv_guest_link_args(packed_metadata),
            "-o",
            str(elf_path),
        ]
        subprocess.check_call(clang_cmd)
        elf_bytes = elf_path.read_bytes()
        _emit_artifact(metadata, opt, "kernel.elf", elf_bytes)
        if opt.debug:
            dump_manager = get_dump_manager(metadata["hash"])
            for helper_path in helper_sources:
                dump_manager.put(helper_path.read_text(), helper_path.name, binary=False)
        objdump_path = _get_llvm_path("bin", "llvm-objdump")
        if os.path.exists(objdump_path):
            disasm = subprocess.check_output([objdump_path, "-d", str(elf_path)], text=True)
            _emit_artifact(metadata, opt, "kernel.disasm", disasm)
        return elf_bytes


def __get_metadata_attr_by_callback(lib, postfix: str, metadata, meta_key: str):
    func_symbol = metadata["kernel_name"] + postfix
    if hasattr(lib, func_symbol):
        callback_func = getattr(lib, func_symbol)
        callback_func.restype = ctypes.c_int64
        callback_func.argtypes = []
        metadata[meta_key] = callback_func()


def _parse_linalg_metadata(linalg: str, metadata: dict):
    """
    Parse Linalg IR to extract metadata required for NPU compilation.
    Extracts and updates the following fields in metadata:
      - mix_mode
      - kernel_name
      - tensor_kinds
      - shared (currently hardcoded)
      - name (combined kernel_name and mix_mode)

    Additionally, removes the mix_mode attribute from the IR.
    """
    # --- Regular expressions and examples ---

    DISABLE_AUTO_TILE_AND_BIND_SUBBLOCK_REGEX = r'hivm.disable_auto_tile_and_bind_subblock'

    # Example: mix_mode = "aiv" -> aiv
    MIX_MODE_REGEX = r'mix_mode\s*=\s*"([^"]+)"'

    # Example: parallel_mode = "mix_simd_simt" -> mix_simd_simt
    PARALLEL_MODE_REGEX = r'parallel_mode\s*=\s*"([^"]+)"'

    # Example: func.func @gather_sorted_kernel(%arg0: ...) -> gather_sorted_kernel
    KERNEL_NAME_REGEX = r"func\.func\s+@(\w+)"

    # Example: %arg1: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32} -> ('1', '0')
    TENSOR_KIND_REGEX = r'%arg(\d+):[^,)]*?\{[^}]*?tt\.tensor_kind\s*=\s*([^:\s}]+)\s*:[^}]*?\}'

    # Example: bitcode = "a.bc"
    BITCODES_REGEX = r'bitcode\s*=\s*(?:"([^"]+)"|\'([^\']+)\'|(\w+))'

    # Note: Compiled Kernel requires to estimate size of shared memory to occupy
    # Currently, NPU backend does not limit on shared memory
    metadata["shared"] = 1
    # Force disable auto tile and bind subblock if attribute is present in module
    metadata["auto_tile_and_bind_subblock"] = not re.search(DISABLE_AUTO_TILE_AND_BIND_SUBBLOCK_REGEX, linalg)
    # the mix mode is also encoded into metadata['name'] for runtime to distinguish
    metadata["mix_mode"] = re.search(MIX_MODE_REGEX, linalg).group(1)
    metadata["parallel_mode"] = re.search(PARALLEL_MODE_REGEX, linalg).group(1)
    metadata["kernel_name"] = re.search(KERNEL_NAME_REGEX, linalg).group(1)
    # Use while "_" to split kernel_name and mix_mode.
    # Check the function load_binary in npu_driver.py.
    metadata["name"] = metadata["kernel_name"] + "_" + metadata["mix_mode"]
    # Parse all tensor kinds from arguments
    metadata["tensor_kinds"] = [int(kind) for _, kind in re.findall(TENSOR_KIND_REGEX, linalg)]
    # init the ub bits of triton kernel for inductor autotune using
    metadata["required_ub_bits"] = 0

    # Parse all bitcode paths
    bitcodes = re.findall(BITCODES_REGEX, linalg)
    metadata["bitcodes"] = [val for group in bitcodes for val in group if val]
    return linalg, metadata


def _parse_ttir_metadata(ttir: str, metadata: dict):
    """
    Parse TTIR to extract metadata required for NPU compilation.
    Extracts and updates the following fields in metadata:
      - kernel_name
      - shared (currently hardcoded)
    """
    # --- Regular expressions and examples ---
    # Example: tt.func @gather_sorted_kernel(%arg0: ...) -> gather_sorted_kernel
    KERNEL_NAME_REGEX = r"tt\.func\spublic\s+@(\w+)"

    # Example: %arg1: memref<?xf32> {tt.divisibility = 16 : i32, tt.tensor_kind = 0 : i32} -> ('1', '0')
    TENSOR_KIND_REGEX = r'%arg(\d+):[^,)]*?\{[^}]*?tt\.tensor_kind\s*=\s*([^:\s}]+)\s*:[^}]*?\}'

    # Note: Compiled Kernel requires to estimate size of shared memory to occupy
    # Currently, NPU backend does not limit on shared memory
    metadata["shared"] = 1
    # Note: Currently, for TTIR inputs, we only support vector kernels.
    metadata["mix_mode"] = "aiv"
    metadata["kernel_name"] = re.search(KERNEL_NAME_REGEX, ttir).group(1)
    metadata["name"] = metadata["kernel_name"] + "_" + metadata["mix_mode"]
    # Parse all tensor kinds from arguments
    metadata["tensor_kinds"] = [int(kind) for _, kind in re.findall(TENSOR_KIND_REGEX, ttir)]
    return metadata


def get_common_bishengir_compile_options(metadata):
    bishengir_target = metadata['target'].arch
    bishengir_target_opt = f"--target={bishengir_target}"
    return [bishengir_target_opt]


def get_auto_bind_sub_block_option(metadata):
    # auto_tile_and_bind_subblock is read from the module.
    # enable_auto_bind_sub_block is set by the user and has a higher priority.
    enable_auto_bind_sub_block = metadata["enable_auto_bind_sub_block"]
    return (
        metadata["auto_tile_and_bind_subblock"]
        if enable_auto_bind_sub_block is None
        else enable_auto_bind_sub_block
    )


def _save_npuir_debug_output(stdout_bytes: bytes, stderr_bytes: bytes, tmpdir: str, metadata_hash: str):
    stdout = stdout_bytes.decode('utf-8') if stdout_bytes else ''
    stderr = stderr_bytes.decode('utf-8') if stderr_bytes else ''
    combined = stdout + stderr
    if not combined.strip():
        combined = "No output captured."
    output_path = os.path.join(tmpdir, "kernel.npuir.mlir")
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(combined)

    dump_manager = get_dump_manager(metadata_hash)
    dump_manager.put(
        Path(output_path).read_text(encoding='utf-8'),
        "kernel.npuir.mlir",
        binary=False
    )


def linalg_to_bin_enable_npu_compile_910_95(linalg: str, metadata, opt):
    linalg, metadata = _parse_linalg_metadata(linalg, metadata)
    with tempfile.TemporaryDirectory() as tmpdir:
        ttadapter_path = os.path.join(tmpdir, "kernel.ttadapter.mlir")
        Path(ttadapter_path).write_text(linalg)
        bin_file = os.path.join(tmpdir, "kernel")
        if _check_bishengir_api_change():
            bin_file_with_ext = "kernel.o"
        else:
            bin_file_with_ext = "kernel_reloc.o"
        bin_path = os.path.join(tmpdir, bin_file_with_ext)
        callback_path = os.path.join(tmpdir, "libkernel.so")
        _compile_option_list = get_common_bishengir_compile_options(metadata)

        multibuffer = metadata["multibuffer"]
        if multibuffer is not None:
            _compile_option_list += [
                f"--enable-auto-multi-buffer={multibuffer}",
            ]

        enable_ubuf_saving = metadata["enable_ubuf_saving"]
        if enable_ubuf_saving is not None:
            _compile_option_list += [
                f"--enable-ubuf-saving={enable_ubuf_saving}",
            ]

        _compile_option_list += [
            f"--enable-auto-bind-sub-block={get_auto_bind_sub_block_option(metadata)}",
        ]

        if force_disable_ffts():
            _compile_option_list += ["--disable-ffts"]
        if _is_ascend_sanitizer_enabled():
            _compile_option_list += ["--enable-sanitizer=true"]
        if not _is_debug_line_info_disabled():
            _compile_option_list += ["--enable-debug-info=true"]

        if _enable_print_ub_bits():
            _compile_option_list += ["--enable-print-memory-allocated-size"]

        enable_hivm_auto_cv_balance = metadata["enable_hivm_auto_cv_balance"]
        if enable_hivm_auto_cv_balance is not None:
            _compile_option_list += \
                [f"--enable-hivm-auto-cv-balance={enable_hivm_auto_cv_balance}"]

        sync_solver = metadata["sync_solver"]
        if sync_solver is not None:
            _compile_option_list += \
                [f"--enable-hivm-graph-sync-solver={sync_solver}"]

        unit_flag = metadata["unit_flag"]
        if unit_flag is not None:
            _compile_option_list += \
                [f"--enable-hivm-unit-flag-sync={unit_flag}"]

        inject_barrier_all = metadata["inject_barrier_all"]
        if inject_barrier_all is not None:
            _compile_option_list += \
                [f"--enable-hivm-inject-barrier-all-sync={inject_barrier_all}"]

        inject_block_all = metadata["inject_block_all"]
        if inject_block_all is not None:
            _compile_option_list += \
                [f"--enable-hivm-inject-block-all-sync={inject_block_all}"]

        limit_auto_multi_buffer_only_for_local_buffer = metadata["limit_auto_multi_buffer_only_for_local_buffer"]
        if limit_auto_multi_buffer_only_for_local_buffer is not None:
            _compile_option_list += \
                [f"--limit-auto-multi-buffer-only-for-local-buffer={limit_auto_multi_buffer_only_for_local_buffer}"]

        set_workspace_multibuffer = metadata["set_workspace_multibuffer"]
        if set_workspace_multibuffer is not None:
            _compile_option_list += \
                [f"--set-workspace-multibuffer={set_workspace_multibuffer}"]

        tile_mix_vector_loop = metadata["tile_mix_vector_loop"]
        if tile_mix_vector_loop is not None:
            _compile_option_list += \
                [f"--tile-mix-vector-loop={tile_mix_vector_loop}"]

        tile_mix_cube_loop = metadata["tile_mix_cube_loop"]
        if tile_mix_cube_loop is not None:
            _compile_option_list += \
                [f"--tile-mix-cube-loop={tile_mix_cube_loop}"]

        auto_multi_buffer = metadata["limit_auto_multi_buffer_of_local_buffer"]
        if auto_multi_buffer is not None:
            _compile_option_list += \
                [f"--limit-auto-multi-buffer-of-local-buffer={auto_multi_buffer}"]

        enable_mixed_cv = metadata["enable_mixed_cv"]
        if enable_mixed_cv is not None:
            _compile_option_list += \
                [f"--enable-mixed-cv={enable_mixed_cv}"]

        enable_cce_vf_auto_sync = metadata["enable_cce_vf_auto_sync"]
        if enable_cce_vf_auto_sync is not None:
            _compile_option_list += \
                [f"--append-bisheng-options=-mllvm --cce-vf-auto-sync={enable_cce_vf_auto_sync}"]

        enable_cce_vf_remove_membar = metadata["enable_cce_vf_remove_membar"]
        if enable_cce_vf_remove_membar is not None:
            _compile_option_list += \
                [f"--append-bisheng-options=-mllvm --cce-vf-remove-membar={enable_cce_vf_remove_membar}"]

        if metadata["enable_vf_fusion"]:
            _compile_option_list += ["--enable-vf-fusion"]

        enable_drop_unit_dims = metadata["enable_drop_unit_dims"]
        if enable_drop_unit_dims is not None:
            _compile_option_list += \
                [f"--enable-drop-unit-dims={enable_drop_unit_dims}"]

        enable_flatten = metadata["enable_flatten"]
        if enable_flatten is not None:
            _compile_option_list += \
                [f"--enable-flatten={enable_flatten}"]

        enable_auto_vectorize_v2 = metadata["enable_auto_vectorize_v2"]
        if enable_auto_vectorize_v2 is not None:
            _compile_option_list += \
                [f"--enable-auto-vectorize-v2={enable_auto_vectorize_v2}"]
        auto_vectorize_v2_max_fused_ops_num = metadata["auto_vectorize_v2_max_fused_ops_num"]
        if auto_vectorize_v2_max_fused_ops_num is not None:
            _compile_option_list += \
                [f"--hfusion-max-fused-ops-in-auto-vectorize-v2={auto_vectorize_v2_max_fused_ops_num}"]
        prevec_max_fused_ops_num = metadata["prevec_max_fused_ops_num"]
        if prevec_max_fused_ops_num is not None:
            _compile_option_list += \
                [f"--hfusion-max-fused-elementwise-ops={prevec_max_fused_ops_num}"]

        disable_auto_inject_block_sync = metadata["disable_auto_inject_block_sync"]
        if disable_auto_inject_block_sync is not None:
            _compile_option_list += \
                [f"--disable-auto-inject-block-sync={disable_auto_inject_block_sync}"]

        bitcodes = metadata["bitcodes"]
        if bitcodes is not None:
            for bitcode in bitcodes:
                _compile_option_list += \
                    [f"--link-aicore-bitcode={bitcode}"]

        if _is_auto_map_parallel_blocks_enabled():
            _compile_option_list += ["--enable-auto-blockify-loop"]
        npu_compiler_path, env = _get_npucompiler_path()
        if npu_compiler_path.endswith("bishengir-compile"):
            _compile_option_list += [
                "--enable-hfusion-compile=true",
                "--enable-triton-kernel-compile=true",
            ]
        bisheng_options = metadata["bisheng_options"]
        if bisheng_options is not None:
            _compile_option_list += [
                f"--append-bisheng-options={bisheng_options}"
            ]
        mix_mode = opt.mix_mode
        if mix_mode in ["aic"]:
            _compile_option_list += ["--disable-hfusion-vectorize=true"]

        if opt.debug:
            _compile_option_list += ["--bishengir-print-ir-after=hivm-inject-sync"]

        cmd_list = (
            [npu_compiler_path, ttadapter_path]
            + _compile_option_list
            + ["-o", bin_file]
        )
        vf_merge_level = metadata["vf_merge_level"]
        if vf_merge_level:
            cmd_list += [f"--enable-vf-merge-level={vf_merge_level}"]

        if opt.debug:
            print(f"[DEBUG] cmd_list: {' '.join(cmd_list)}")

        try:
            ret = subprocess.run(
                cmd_list,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True
            )
        except subprocess.CalledProcessError as e:
            if opt.debug:
                _save_npuir_debug_output(e.stdout, e.stderr, tmpdir, metadata["hash"])
            raise

        if opt.debug:
            _save_npuir_debug_output(ret.stdout, ret.stderr, tmpdir, metadata["hash"])

        stdout_str = ret.stdout.decode('utf-8') if ret.stdout else ''
        match = re.search(r'UB\s+size\s*=\s*(\d+)\s*bits', stdout_str)
        if match:
            # get the ub bits of triton kernel from bisheng for inductor autotune using
            metadata["required_ub_bits"] = int(match.group(1))

        if not Path(bin_path).exists():
            error_msg = ret.stderr.decode('utf-8') if ret.stderr else ''
            print(f"[DEBUG] {bin_path} is not found")
            print(f"[DEBUG] Stderr:\n{error_msg}")
            raise subprocess.CalledProcessError(ret.returncode, cmd_list, ret.stdout, ret.stderr)

        if Path(callback_path).is_file():
            lib = ctypes.CDLL(callback_path)
            __get_metadata_attr_by_callback(lib, "_infer_task_type_function", metadata, "bs_task_type")
            __get_metadata_attr_by_callback(lib, "_infer_workspace_shape_function", metadata, "workspace_size")
            __get_metadata_attr_by_callback(lib, "_infer_sync_block_lock_num_function", metadata, "lock_num")
            __get_metadata_attr_by_callback(lib, "_infer_sync_block_lock_init_function", metadata, "lock_init_val")

        return Path(bin_path).read_bytes()


def linalg_to_bin_enable_npu_compile_A2_A3(linalg: str, metadata, opt):
    linalg, metadata = _parse_linalg_metadata(linalg, metadata)
    with tempfile.TemporaryDirectory() as tmpdir:
        ttadapter_path = os.path.join(tmpdir, "kernel.ttadapter.mlir")
        Path(ttadapter_path).write_text(linalg)
        bin_file = os.path.join(tmpdir, "kernel")
        if _check_bishengir_api_change():
            bin_file_with_ext = "kernel.o"
        else:
            bin_file_with_ext = "kernel_reloc.o"
        if _check_bishengir_is_regbased():
            bishengir_hivm_opt = "--reg-based=true"
        else:
            bishengir_hivm_opt = "--enable-hivm-compile=true"
        bin_path = os.path.join(tmpdir, bin_file_with_ext)
        callback_path = os.path.join(tmpdir, "libkernel.so")
        _compile_option_list = [
            f"--target={NPUUtils().get_arch()}",
        ]

        multibuffer = metadata["multibuffer"]
        if multibuffer is not None:
            _compile_option_list += [
                f"--enable-auto-multi-buffer={multibuffer}",
            ]

        enable_ubuf_saving = metadata["enable_ubuf_saving"]
        if enable_ubuf_saving is not None:
            _compile_option_list += [
                f"--enable-ubuf-saving={enable_ubuf_saving}",
            ]

        _compile_option_list += [
            f"--enable-auto-bind-sub-block={get_auto_bind_sub_block_option(metadata)}",
        ]

        if _is_ascend_sanitizer_enabled():
            _compile_option_list += ["--enable-sanitizer=true"]
        if not _is_debug_line_info_disabled():
            _compile_option_list += ["--enable-debug-info=true"]

        if _enable_print_ub_bits():
            _compile_option_list += ["--enable-print-memory-allocated-size"]

        if _enable_dump_memory_info():
            _compile_option_list += ["--enable-memory-display=true"]

        enable_hivm_auto_cv_balance = metadata["enable_hivm_auto_cv_balance"]
        if enable_hivm_auto_cv_balance is not None:
            _compile_option_list += \
                [f"--enable-hivm-auto-cv-balance={enable_hivm_auto_cv_balance}"]

        sync_solver = metadata["sync_solver"]
        if sync_solver is not None:
            _compile_option_list += [
                f"--enable-hivm-graph-sync-solver={sync_solver}",
                f"--enable-hivm-cross-core-gss={sync_solver}",
            ]

        unit_flag = metadata["unit_flag"]
        if unit_flag is not None:
            _compile_option_list += \
                [f"--enable-hivm-unit-flag-sync={unit_flag}"]

        enable_drop_unit_dims = metadata["enable_drop_unit_dims"]
        if enable_drop_unit_dims is not None:
            _compile_option_list += \
                [f"--enable-drop-unit-dims={enable_drop_unit_dims}"]

        enable_flatten = metadata["enable_flatten"]
        if enable_flatten is not None:
            _compile_option_list += \
                [f"--enable-flatten={enable_flatten}"]

        enable_auto_vectorize_v2 = metadata["enable_auto_vectorize_v2"]
        if enable_auto_vectorize_v2 is not None:
            _compile_option_list += \
                [f"--enable-auto-vectorize-v2={enable_auto_vectorize_v2}"]

        inject_barrier_all = metadata["inject_barrier_all"]
        if inject_barrier_all is not None:
            _compile_option_list += \
                [f"--enable-hivm-inject-barrier-all-sync={inject_barrier_all}"]

        inject_block_all = metadata["inject_block_all"]
        if inject_block_all is not None:
            _compile_option_list += \
                [f"--enable-hivm-inject-block-all-sync={inject_block_all}"]

        limit_auto_multi_buffer_only_for_local_buffer = metadata["limit_auto_multi_buffer_only_for_local_buffer"]
        if limit_auto_multi_buffer_only_for_local_buffer is not None:
            _compile_option_list += \
                [f"--limit-auto-multi-buffer-only-for-local-buffer={limit_auto_multi_buffer_only_for_local_buffer}"]

        set_workspace_multibuffer = metadata["set_workspace_multibuffer"]
        if set_workspace_multibuffer is not None:
            _compile_option_list += \
                [f"--set-workspace-multibuffer={set_workspace_multibuffer}"]

        tile_mix_vector_loop = metadata["tile_mix_vector_loop"]
        if tile_mix_vector_loop is not None:
            _compile_option_list += \
                [f"--tile-mix-vector-loop={tile_mix_vector_loop}"]

        tile_mix_cube_loop = metadata["tile_mix_cube_loop"]
        if tile_mix_cube_loop is not None:
            _compile_option_list += \
                [f"--tile-mix-cube-loop={tile_mix_cube_loop}"]

        auto_multi_buffer = metadata["limit_auto_multi_buffer_of_local_buffer"]
        if auto_multi_buffer is not None:
            _compile_option_list += \
                [f"--limit-auto-multi-buffer-of-local-buffer={auto_multi_buffer}"]

        disable_auto_inject_block_sync = metadata["disable_auto_inject_block_sync"]
        if disable_auto_inject_block_sync is not None:
            _compile_option_list += \
                [f"--disable-auto-inject-block-sync={disable_auto_inject_block_sync}"]

        bitcodes = metadata["bitcodes"]
        if bitcodes is not None:
            for bitcode in bitcodes:
                _compile_option_list += \
                    [f"--link-aicore-bitcode={bitcode}"]

        enable_libdevice = os.getenv("TRITON_ENABLE_LIBDEVICE", False)
        if (enable_libdevice):
            _compile_option_list += [
                f"--link-aicore-bitcode={get_libdevice()}"
            ]
        
        disable_size_align_for_cast = metadata["disable_size_align_for_cast"]
        if disable_size_align_for_cast is not None:
            _compile_option_list += \
                [f"--disable-size-align-for-cast={disable_size_align_for_cast}"]

        if _is_auto_map_parallel_blocks_enabled():
            _compile_option_list += ["--enable-auto-blockify-loop"]
        npu_compiler_path, env = _get_npucompiler_path()
        if npu_compiler_path.endswith("bishengir-compile"):
            _compile_option_list += [
                "--enable-hfusion-compile=true",
                bishengir_hivm_opt,
                "--enable-triton-kernel-compile=true",
            ]

        if opt.debug:
            _compile_option_list += ["--bishengir-print-ir-after=hivm-inject-sync"]
        cmd_list = (
            [npu_compiler_path, ttadapter_path]
            + _compile_option_list
            + ["-o", bin_file]
        )
        if opt.debug:
            print(f"[DEBUG] cmd_list: {' '.join(cmd_list)}")

        try:
            ret = subprocess.run(
                cmd_list,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True
            )
        except subprocess.CalledProcessError as e:
            if opt.debug:
                _save_npuir_debug_output(e.stdout, e.stderr, tmpdir, metadata["hash"])
            raise

        if opt.debug:
            _save_npuir_debug_output(ret.stdout, ret.stderr, tmpdir, metadata["hash"])

        stdout_str = ret.stdout.decode('utf-8') if ret.stdout else ''
        match = re.search(r'UB\s+size\s*=\s*(\d+)\s*bits', stdout_str)
        if match:
            metadata["required_ub_bits"] = int(match.group(1))

        if not Path(bin_path).exists():
            error_msg = ret.stderr.decode('utf-8') if ret.stderr else ''
            print(f"[DEBUG] {bin_path} is not found")
            print(f"[DEBUG] Stderr:\n{error_msg}")
            raise subprocess.CalledProcessError(ret.returncode, cmd_list, ret.stdout, ret.stderr)

        if Path(callback_path).is_file():
            lib = ctypes.CDLL(callback_path)
            __get_metadata_attr_by_callback(lib, "_infer_task_type_function", metadata, "bs_task_type")
            __get_metadata_attr_by_callback(lib, "_infer_workspace_shape_function", metadata, "workspace_size")
            __get_metadata_attr_by_callback(lib, "_infer_sync_block_lock_num_function", metadata, "lock_num")
            __get_metadata_attr_by_callback(lib, "_infer_sync_block_lock_init_function", metadata, "lock_init_val")

        return Path(bin_path).read_bytes()


def get_libdevice():
    current = os.path.dirname(__file__)
    return os.path.join(current, "lib/libdevice.10.bc")


@dataclass(frozen=True)
class NPUOptions:
    debug: bool = False
    sanitize_overflow: bool = True
    llvm_version: int = 15
    kernel_name: str = "triton_"
    arch: str = ""

    cluster_dims: tuple = (1, 1, 1)
    num_warps: int = 4
    num_ctas: int = 1
    num_stages: int = 1
    warp_size: int = 32
    num_buffers_warp_spec: int = 0
    num_consumer_groups: int = 0
    reg_dec_producer: int = 0
    reg_inc_consumer: int = 0

    auto_blockify_size: int = 1
    compile_on_910_95: bool = is_compile_on_910_95
    optimize_dynamic_offset: bool = False
    enable_mask_fallback_conversion: bool = False
    enable_warp_specialization: bool = False
    enable_nd2nz_on_vector: bool = False
    enable_persistent: bool = False
    optimize_epilogue: bool = False
    enable_fp_fusion: bool = True
    allow_fp8e4nv: bool = False
    auto_tile_and_bind_subblock: bool = True
    vf_merge_level: int = 0
    supported_fp8_dtypes: Tuple[str] = ("fp8e5", "fp8e4b15", "fp8e4nv", "fp8e4b8", "fp8e5b16")
    deprecated_fp8_dtypes: Tuple[str] = ()
    vf_merge_level: int = 1
    default_dot_input_precision: str = "ieee"
    allowed_dot_input_precisions: Tuple[str] = ("ieee", "hf32")
    max_num_imprecise_acc_default: int = 0
    extern_libs: dict = None
    bisheng_options: str = "-cce-link-aicore-ll-module " + get_libdevice()

    multibuffer: bool = not is_compile_on_910_95
    enable_ubuf_saving: bool = None
    enable_auto_bind_sub_block: bool = None
    enable_select_analysis: bool = True
    enable_hivm_auto_cv_balance: bool = None
    sync_solver: bool = None
    unit_flag: bool = None
    enable_cce_vf_auto_sync: bool = None
    enable_cce_vf_remove_membar: bool = None
    enable_drop_unit_dims: bool = None
    enable_flatten: bool = None
    enable_auto_vectorize_v2: bool = None
    auto_vectorize_v2_max_fused_ops_num: int = None
    prevec_max_fused_ops_num: int = None
    inject_barrier_all: bool = None
    inject_block_all: bool = None
    disable_size_align_for_cast: bool = None
    limit_auto_multi_buffer_only_for_local_buffer: bool = None
    limit_auto_multi_buffer_of_local_buffer: str = None
    set_workspace_multibuffer: int = None
    tile_mix_vector_loop: int = None
    tile_mix_cube_loop: int = None
    disable_auto_inject_block_sync: bool = None
    enable_mixed_cv: bool = None
    enable_vf_fusion: bool = False
    add_auto_scheduling: bool = False

    stream: int = None
    parallel_mode: str = "simd"
    force_simt_only: bool = False
    force_simt_template: bool = False
    # only take effect on the simt-only & simd-simt-mix scenarios
    shared_mem_dynamic_size: int = None
    # enable_bishengir_simt_optimization is passed as
    # -enable-bishengir-simt-optimization flag to bishengir-compile.
    enable_bishengir_simt_optimization: int = 000
    # compile_mode: "simd" (default), "unstructured_in_simt", "simt_only"
    # When compile_mode is provided, it automatically sets other fields
    compile_mode: str = "simd"
    mix_mode: str = ""
    simt_stack_limit: int = None
    # take effect on the reorder instruction pattern for SIMT. The pattern is disabled by default.
    enable_simt_reorder_instruction: bool = False
    # disable simt fma optimization to get high precision
    disable_fma: bool = False

    def __post_init__(self):
        # Parse compile_mode and set related fields
        if self.compile_mode == "simd":
            object.__setattr__(self, "parallel_mode", "simd")
        elif self.compile_mode == "unstructured_in_simt":
            # For historical compatibility reasons, force_simt_template will still be used.
            object.__setattr__(self, "force_simt_template", True)
        elif self.compile_mode == "simt_only":
            object.__setattr__(self, "force_simt_only", True)
            object.__setattr__(self, "parallel_mode", "simt")

        if self.force_simt_only:
            if self.shared_mem_dynamic_size is None:
                object.__setattr__(self, "shared_mem_dynamic_size", 122880)
        else:
            object.__setattr__(self, "shared_mem_dynamic_size", 221184)

    def hash(self):
        key = "_".join([f"{name}-{val}" for name, val in self.__dict__.items()])
        return hashlib.sha256(key.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CPUOptions:
    debug: bool = False
    sanitize_overflow: bool = True
    llvm_version: int = 15
    kernel_name: str = "triton_"
    binary_ext: str = "cpuasm"
    target_triple: str = ""
    target_cpu: str = ""
    target_features: str = ""
    riscv_vectorize_width: int = 0
    target_abi: str = ""
    target_data_layout: str = ""
    target_sysroot: str = ""
    qemu_executable: str = "qemu-riscv64"
    qemu_cpu: str = ""
    qemu_sysroot: str = ""
    qemu_stack_size: int = 0
    qemu_partition_workers: int = 1
    qemu_partition_axis: int = 0
    qemu_partition_arg_indices_json: str = ""
    qemu_partition_arg_names_json: str = ""
    qemu_partition_dependencies_json: str = ""
    qemu_partition_linkages_json: str = ""
    emit_artifacts_dir: str = ""
    stop_after_hivm: bool = False
    rvv_opt_level: str = ""

    cluster_dims: tuple = (1, 1, 1)
    num_warps: int = -1
    num_ctas: int = -1
    num_stages: int = -1

    enable_warp_specialization: bool = False
    enable_persistent: bool = False
    optimize_epilogue: bool = False
    auto_blockify_size: int = 1
    compile_on_910_95: bool = is_compile_on_910_95
    optimize_dynamic_offset: bool = False
    enable_mask_fallback_conversion: bool = False
    enable_nd2nz_on_vector: bool = False
    enable_fp_fusion: bool = True
    allow_fp8e4nv: bool = False
    supported_fp8_dtypes: Tuple[str] = ("fp8e5", "fp8e4b15", "fp8e4nv", "fp8e4b8", "fp8e5b16")
    deprecated_fp8_dtypes: Tuple[str] = ()
    default_dot_input_precision: str = "ieee"
    allowed_dot_input_precisions: Tuple[str] = ("ieee", "hf32")
    max_num_imprecise_acc_default: int = 0
    extern_libs: dict = None
    enable_select_analysis: bool = True
    add_auto_scheduling: bool = False
    force_simt_template: bool = False

    def __post_init__(self):
        env_partition_workers = os.getenv("TRITON_QEMU_PARTITION_WORKERS")
        env_partition_axis = os.getenv("TRITON_QEMU_PARTITION_AXIS")
        env_partition_arg_indices = os.getenv("TRITON_QEMU_PARTITION_ARG_INDICES", "")
        env_partition_arg_names = os.getenv("TRITON_QEMU_PARTITION_ARG_NAMES", "")
        env_partition_dependencies = os.getenv("TRITON_QEMU_PARTITION_DEPENDENCIES", "")
        env_partition_linkages = os.getenv("TRITON_QEMU_PARTITION_LINKAGES", "")
        env_qemu_executable = os.getenv("TRITON_QEMU_EXECUTABLE", "")
        env_qemu_cpu = os.getenv("TRITON_QEMU_CPU", "")
        env_qemu_sysroot = os.getenv("TRITON_QEMU_SYSROOT", "")
        env_qemu_stack_size = os.getenv("TRITON_QEMU_STACK_SIZE", "")
        env_target_features = os.getenv("TRITON_CPU_TARGET_FEATURES", "")
        env_riscv_vectorize_width = os.getenv("TRITON_CPU_RISCV_VECTORIZE_WIDTH", "")

        if env_partition_workers:
            object.__setattr__(self, "qemu_partition_workers", int(env_partition_workers))
        if env_partition_axis:
            object.__setattr__(self, "qemu_partition_axis", int(env_partition_axis))
        if env_partition_arg_indices:
            object.__setattr__(self, "qemu_partition_arg_indices_json", env_partition_arg_indices)
        if env_partition_arg_names:
            object.__setattr__(self, "qemu_partition_arg_names_json", env_partition_arg_names)
        if env_partition_dependencies:
            object.__setattr__(self, "qemu_partition_dependencies_json", env_partition_dependencies)
        if env_partition_linkages:
            object.__setattr__(self, "qemu_partition_linkages_json", env_partition_linkages)
        if env_qemu_executable:
            object.__setattr__(self, "qemu_executable", env_qemu_executable)
        if env_qemu_cpu:
            object.__setattr__(self, "qemu_cpu", env_qemu_cpu)
        if env_qemu_sysroot:
            object.__setattr__(self, "qemu_sysroot", env_qemu_sysroot)
        if env_qemu_stack_size:
            object.__setattr__(self, "qemu_stack_size", int(env_qemu_stack_size))
        if env_target_features:
            object.__setattr__(self, "target_features", env_target_features)
        if env_riscv_vectorize_width:
            object.__setattr__(self, "riscv_vectorize_width", int(env_riscv_vectorize_width))

        if self.qemu_partition_workers < 1:
            object.__setattr__(self, "qemu_partition_workers", 1)
        backend_arch = os.getenv("TRITON_CPU_BACKEND_ARCH", "")
        if backend_arch.startswith("riscv64"):
            if not self.target_triple:
                object.__setattr__(self, "target_triple", DEFAULT_RISCV_TARGET_TRIPLE)
            if not self.target_cpu:
                object.__setattr__(self, "target_cpu", DEFAULT_RISCV_TARGET_CPU)
            if not self.target_features:
                object.__setattr__(self, "target_features", DEFAULT_RISCV_TARGET_FEATURES)
            if not self.target_abi:
                object.__setattr__(self, "target_abi", DEFAULT_RISCV_TARGET_ABI)
            if not self.target_data_layout:
                object.__setattr__(self, "target_data_layout", DEFAULT_RISCV_DATA_LAYOUT)
            if not self.target_sysroot and os.path.isdir("/usr/riscv64-linux-gnu"):
                object.__setattr__(self, "target_sysroot", "/usr/riscv64-linux-gnu")
            if not self.qemu_sysroot and os.path.isdir("/usr/riscv64-linux-gnu"):
                object.__setattr__(self, "qemu_sysroot", "/usr/riscv64-linux-gnu")
            if self.qemu_stack_size <= 0:
                object.__setattr__(self, "qemu_stack_size", DEFAULT_RISCV_QEMU_STACK_SIZE)
            object.__setattr__(self, "binary_ext", "cpuelf")

    def hash(self):
        key = "_".join([f"{name}-{val}" for name, val in self.__dict__.items()])
        return hashlib.sha256(key.encode("utf-8")).hexdigest()


@register_descriptor
class AscendAttrsDescriptor(AttrsDescriptor):

    # For now we collect shapes of tensor at runtime.
    # We comment out the following func but keep it for future reference.
    def _add_backend_properties(self, params=None, values=None):
        pass


def ttir_to_npubin(mod, metadata, opt):
    # Get Triton-MLIR as string
    ttir_code = str(mod)
    metadata = _parse_ttir_metadata(ttir_code, metadata)
    with tempfile.TemporaryDirectory() as tmpdir:
        # prepare input
        src_path = os.path.join(tmpdir, "kernel.ttir.mlir")
        Path(src_path).write_text(ttir_code)
        # prepare output
        bin_file = os.path.join(tmpdir, "kernel")
        bin_path = os.path.join(tmpdir, "kernel.o")
        # build compile options
        _compile_option_list = get_common_bishengir_compile_options(metadata)
        if opt.force_simt_only:
            _compile_option_list += ["--enable-hivm-compile=false"]
            _compile_option_list += ["--enable-triton-ir-compile"]
            _compile_option_list += ["--pure-simt"]
            _compile_option_list += [f"--num-warps={opt.num_warps}"]
            _compile_option_list += [f"--threads-per-warp={opt.warp_size}"]
            if opt.enable_bishengir_simt_optimization != 000:
                _compile_option_list += [f"--enable-bishengir-simt-optimization={opt.enable_bishengir_simt_optimization}"]
            if opt.simt_stack_limit:
                _compile_option_list += [f"--simt-stack-limit={opt.simt_stack_limit}"]
            if opt.shared_mem_dynamic_size is not None:
                _compile_option_list += [f"--shared-mem-dynamic-size={opt.shared_mem_dynamic_size}"]
            if opt.enable_simt_reorder_instruction:
                _compile_option_list += ["--enable-simt-reorder-instruction=true"]
            if opt.disable_fma:
                _compile_option_list += [f"--disable-fma"]

        npu_compiler_path, env = _get_npucompiler_path()
        cmd_list = (
            [npu_compiler_path, src_path]
            + _compile_option_list
            + ["-o", bin_file]
        )
        ret = subprocess.run(cmd_list, env = env, capture_output = True, check = True)
        if not Path(bin_path).exists():
            error_msg = ret.stderr.decode('utf-8')
            print(f"[DEBUG] {bin_path} is not found")
            print(f"[DEBUG] Stderr:\n{error_msg}")
            raise subprocess.CalledProcessError(ret.returncode, cmd_list, ret.stdout, ret.stderr)
        return Path(bin_path).read_bytes()


class AscendBackend(BaseBackend):

    @staticmethod
    def supports_target(target: GPUTarget):
        return target.backend == "cpu" or target.backend == "npu"

    def __init__(self, target: GPUTarget) -> None:
        super().__init__(target)
        if target.backend == "cpu":
            self.binary_ext = "cpuasm"
        elif target.backend == "npu":
            self.binary_ext = "npubin"

    def parse_options(self, opts) -> Any:
        # TODO: get available targets when building options?
        if self.target.backend == "npu":
            args = {
                k: opts[k]
                for k in NPUOptions.__dataclass_fields__.keys()
                if k in opts
            }
            args.setdefault("arch", self.target.arch)
            options = NPUOptions(**args)
        else:
            args = {
                k: opts[k]
                for k in CPUOptions.__dataclass_fields__.keys()
                if k in opts
            }
            options = CPUOptions(**args)
        return options

    def pack_metadata(self, metadata):
        if self.target.backend == "cpu":
            return {
                "kernel_name": metadata.name.split()[0],
                "hash": metadata.hash,
                "debug": metadata.debug,
                "signature": metadata.signature,
                "binary_ext": metadata.binary_ext,
                "arg_descriptors": metadata.arg_descriptors,
                "target_triple": metadata.target_triple,
                "target_cpu": metadata.target_cpu,
                "target_features": metadata.target_features,
                "riscv_vectorize_width": metadata.riscv_vectorize_width,
                "target_abi": metadata.target_abi,
                "target_data_layout": metadata.target_data_layout,
                "target_sysroot": metadata.target_sysroot,
                "qemu_executable": metadata.qemu_executable,
                "qemu_cpu": metadata.qemu_cpu,
                "qemu_sysroot": metadata.qemu_sysroot,
                "qemu_stack_size": metadata.qemu_stack_size,
                "qemu_partition_workers": metadata.qemu_partition_workers,
                "qemu_partition_axis": metadata.qemu_partition_axis,
                "qemu_partition_arg_indices_json": metadata.qemu_partition_arg_indices_json,
                "qemu_partition_arg_names_json": metadata.qemu_partition_arg_names_json,
                "qemu_partition_dependencies_json": metadata.qemu_partition_dependencies_json,
                "qemu_partition_linkages_json": metadata.qemu_partition_linkages_json,
                "arg_names": metadata.arg_names,
                "emit_artifacts_dir": metadata.emit_artifacts_dir,
                "clang_march": _riscv_march_from_target_features(
                    metadata.target_features
                ),
                "qemu_total_memref_args": getattr(metadata, "qemu_total_memref_args", 0),
                "qemu_hidden_memref_args": getattr(metadata, "qemu_hidden_memref_args", 0),
                "qemu_pointer_arg_order": getattr(metadata, "qemu_pointer_arg_order", []),
                "qemu_visible_tensor_args": getattr(metadata, "qemu_visible_tensor_args", 0),
                "qemu_scalar_args": getattr(metadata, "qemu_scalar_args", 0),
                "qemu_trailing_launch_args": getattr(metadata, "qemu_trailing_launch_args", 0),
                "qemu_launch_arg_layout": getattr(metadata, "qemu_launch_arg_layout", ""),
                "qemu_explicit_abi_args": getattr(metadata, "qemu_explicit_abi_args", []),
                "qemu_launcher_version": getattr(metadata, "qemu_launcher_version", "ttadapter-abi-v2"),
            }
        # collect necessary metadata to launch kernels
        # TORCHINDUCTOR_UNIQUE_KERNEL_NAMES=1 could set unique name.
        # Get this name as the kernel_name to CANN runtime.
        # kernel_name is unique to Ascend backend and should not be public.
        # CANN runtime limits the length of kernel name <= 50.
        # Considering '\n' is appended, thus the real kernel name <= 49.
        KERNEL_NAME_MAX_LEN = 49
        kernel_name_orig, _ = metadata.name.rsplit("_", 1)
        if len(kernel_name_orig) > KERNEL_NAME_MAX_LEN:
            kernel_name = kernel_name_orig[-KERNEL_NAME_MAX_LEN:]
        else:
            kernel_name = kernel_name_orig
        return {
            "kernel_name": kernel_name,
            "hash": metadata.hash,
            "debug": metadata.debug,
            "tensor_kinds": metadata.tensor_kinds,
        }

    def get_codegen_implementation(self):
        # Note: a dict of functions is required to generate vendor-specific code piecies
        #       e.g. convert custom types like fp8e4b15
        from triton.backends.ascend import _apply_ascend_patch
        _apply_ascend_patch()
        codegen_fns = {"min_dot_size": min_dot_size(self.target)}
        return codegen_fns

    def load_dialects(self, ctx):
        ascend.load_dialects(ctx)

    def get_attrs_descriptor(self, params, args):
        return AscendAttrsDescriptor(params, args)

    def add_stages(self, stages, options):
        if self.target.backend == "npu":
            stages["ttir"] = lambda src, metadata: make_ttir(src, metadata, options)
            if options.force_simt_only:
                stages["npubin"] = (
                    lambda src, metadata: ttir_to_npubin(
                        src, metadata, options
                    )
                )
                return
            stages["ttadapter"] = lambda src, metadata: ttir_to_linalg(
                src, metadata, options, named_ops=True
            )
            if options.compile_on_910_95:
                stages["npubin"] = (
                    lambda src, metadata: linalg_to_bin_enable_npu_compile_910_95(
                        src, metadata, options
                    )
                )
            else:
                stages["npubin"] = (
                    lambda src, metadata: linalg_to_bin_enable_npu_compile_A2_A3(
                        src, metadata, options
                    )
                )
        else:
            stages["ttir"] = lambda src, metadata: make_ttir(src, metadata, options)
            stages["ttadapter"] = lambda src, metadata: ttir_to_linalg(
                src, metadata, options
            )
            stages["hivm"] = lambda src, metadata: ttadapter_to_hivm(
                src, metadata, options
            )
            if options.stop_after_hivm:
                return
            if _is_riscv_target(options):
                stages["llir"] = lambda src, metadata: hivm_to_llir(
                    src, metadata, options
                )
            else:
                stages["llir"] = lambda src, metadata: linalg_to_llir(
                    src, metadata, options
                )
            stages["cpuasm"] = lambda src, metadata: llir_to_cpuasm(
                src, metadata, options
            )
            if _is_riscv_target(options):
                stages["cpuelf"] = lambda src, metadata: cpuasm_to_cpuelf(
                    src, metadata, options
                )

    @functools.lru_cache()
    def hash(self):
        # TODO fetch compiler version
        version_key = self.target
        return str(version_key)

    def get_module_map(self) -> Dict[str, ModuleType]:
        return {}
