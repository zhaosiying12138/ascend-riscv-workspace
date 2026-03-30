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
import json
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


def _normalize_asm_source(kernel):
    return kernel if isinstance(kernel, str) else kernel.decode("utf-8")


def _get_clang_riscv_args(packed_metadata):
    march = packed_metadata.get("clang_march", "rv64gcv_zfh_zvl128b")
    args = [
        "--target=riscv64-unknown-linux-gnu",
        "-fuse-ld=lld",
        "-nostdlib",
        "-static",
        "-Wl,-e,_start",
        "-Wl,--build-id=none",
        f"-march={march}",
    ]
    target_abi = packed_metadata.get("target_abi", "")
    if target_abi:
        args.append(f"-mabi={target_abi}")
    return args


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
    expected_num_bytes = updated.numel() * updated.element_size()
    if byte_tensor.numel() != expected_num_bytes:
        raise RuntimeError(
            f"Unexpected output size for {path}: got {byte_tensor.numel()} bytes, "
            f"expected {expected_num_bytes}"
        )
    updated.view(torch.uint8).copy_(byte_tensor)
    with torch.no_grad():
        original.copy_(updated.to(device=original.device, dtype=original.dtype))


def _parse_partition_json(raw_value, default):
    if not raw_value:
        return default
    if isinstance(raw_value, str):
        return json.loads(raw_value)
    return raw_value


def _get_partition_arg_indices(signature_items, packed_metadata):
    raw_names = _parse_partition_json(
        packed_metadata.get("qemu_partition_arg_names_json", ""), []
    )
    if raw_names:
        arg_descriptors = packed_metadata.get("arg_descriptors", [])
        name_to_index = {desc["name"]: int(desc["arg_index"]) for desc in arg_descriptors}
        missing = [name for name in raw_names if name not in name_to_index]
        if missing:
            raise RuntimeError(f"Unknown partition arg names: {missing}")
        return {name_to_index[name] for name in raw_names}
    raw_indices = _parse_partition_json(
        packed_metadata.get("qemu_partition_arg_indices_json", ""), []
    )
    if raw_indices:
        return {int(idx) for idx in raw_indices}
    return {
        arg_index
        for arg_index, (_, ty) in enumerate(signature_items)
        if ty.startswith("*")
    }


def _slice_tensor_partition(tensor: torch.Tensor, axis: int, partition_id: int, partition_count: int):
    if tensor.dim() == 0:
        raise RuntimeError("Cannot partition a scalar tensor argument")
    dim_size = tensor.shape[axis]
    base = dim_size // partition_count
    rem = dim_size % partition_count
    part_size = base + (1 if partition_id < rem else 0)
    start = partition_id * base + min(partition_id, rem)
    return tensor.narrow(axis, start, part_size)


def _materialize_partition_args(signature_items, args, packed_metadata, partition_id: int):
    partition_count = int(packed_metadata.get("qemu_partition_workers", 1))
    axis = int(packed_metadata.get("qemu_partition_axis", 0))
    partition_arg_indices = _get_partition_arg_indices(signature_items, packed_metadata)
    partitioned_args = list(args)
    for arg_index, ((_, ty), arg) in enumerate(zip(signature_items, args)):
        if arg_index not in partition_arg_indices or not ty.startswith("*") or arg is None:
            continue
        if not isinstance(arg, torch.Tensor):
            raise TypeError(
                f"Partitioned RISCV launcher expects tensor arguments for pointer parameter {arg_index}"
            )
        partitioned_args[arg_index] = _slice_tensor_partition(arg, axis, partition_id, partition_count)
    return partitioned_args


def _build_partition_waves(partition_count: int, dependencies):
    deps_by_consumer = {partition_id: set() for partition_id in range(partition_count)}
    users_by_producer = {partition_id: set() for partition_id in range(partition_count)}
    for producer, consumer in dependencies:
        producer = int(producer)
        consumer = int(consumer)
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
        raise RuntimeError("Partition dependency graph contains a cycle")
    return waves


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
        if not isinstance(producer_tensor, torch.Tensor) or not isinstance(consumer_tensor, torch.Tensor):
            raise TypeError("Partition linkage currently supports tensor arguments only")
        if producer_tensor.shape != consumer_tensor.shape:
            raise RuntimeError(
                f"Partition linkage shape mismatch: producer {producer_tensor.shape} vs consumer {consumer_tensor.shape}"
            )
        with torch.no_grad():
            consumer_tensor.copy_(producer_tensor)


def _generate_riscv_guest_src(signature_items, kernel_name: str) -> str:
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

    extern_args: List[str] = []
    setup_lines: List[str] = []
    call_args: List[str] = []
    save_lines: List[str] = []
    ptr_index = 0

    for arg_index, (_, ty) in enumerate(signature_items):
        if ty.startswith("*"):
            var_name = f"arg{arg_index}"
            extern_args.append(f"void *{var_name}")
            setup_lines.append(
                f"  void *{var_name} = load_arg_buffer(argv[2 + {ptr_index}], metas[{arg_index}].size_bytes);"
            )
            save_lines.append(
                f"  save_arg_buffer(argv[2 + {ptr_index}], {var_name}, metas[{arg_index}].size_bytes);"
            )
            call_args.append(var_name)
            ptr_index += 1
            continue

        c_type = _c_scalar_type(ty)
        var_name = f"arg{arg_index}"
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
        call_args.append(var_name)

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

void _start(void) {{
  register ulong *sp asm("sp");
  ulong argc = sp[0];
  char **argv = (char **)&sp[1];
  struct arg_meta metas[{len(signature_items)}];

  if (argc < {2 + ptr_index})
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
    filename = f"{kernel_name}_riscv64_qemu.elf"
    cache_path = cache.get_file(filename)
    if cache_path is not None:
        return cache_path

    guest_src = _generate_riscv_guest_src(signature_items, kernel_name)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        asm_src_path = tmpdir / "kernel.s"
        guest_src_path = tmpdir / "guest_runner.c"
        elf_path = tmpdir / "kernel.elf"
        asm_src_path.write_text(asm_src)
        guest_src_path.write_text(guest_src)

        if packed_metadata.get("debug"):
            dump_manager = get_dump_manager(packed_metadata["hash"])
            dump_manager.put(guest_src, "kernel_riscv_guest_runner.c", binary=False)
            dump_manager.put(asm_src, "kernel_riscv_guest_kernel.s", binary=False)

        clang_cmd = [
            _get_llvm_path("bin", "clang"),
            *_get_clang_riscv_args(packed_metadata),
            str(guest_src_path),
            str(asm_src_path),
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
            return cache.put(f.read(), filename, binary=True)


def _materialize_prebuilt_elf(elf_bytes: bytes, packed_metadata):
    cache = get_cache_manager(packed_metadata["hash"])
    filename = f"{packed_metadata['kernel_name']}_prebuilt_riscv64_qemu.elf"
    cache_path = cache.get_file(filename)
    if cache_path is not None:
        return cache_path
    _emit_runtime_artifact(packed_metadata, "kernel.elf", elf_bytes, binary=True)
    return cache.put(elf_bytes, filename, binary=True)


def _launch_single_riscv_partition(
    elf_path,
    signature_items,
    packed_metadata,
    partition_args,
    partition_id: int,
):
    qemu_executable = packed_metadata.get("qemu_executable", "qemu-riscv64")
    qemu_sysroot = packed_metadata.get("qemu_sysroot", "")
    qemu_cpu = packed_metadata.get("qemu_cpu", "")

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
        cmd += [elf_path, str(meta_path), *ptr_paths]
        subprocess.check_call(cmd)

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
        partition_count = int(packed_metadata.get("qemu_partition_workers", 1))
        dependencies = _parse_partition_json(
            packed_metadata.get("qemu_partition_dependencies_json", ""), []
        )
        linkages = _parse_partition_json(
            packed_metadata.get("qemu_partition_linkages_json", ""), []
        )

        if partition_count <= 1:
            _launch_single_riscv_partition(
                elf_path, signature_items, packed_metadata, args, 0
            )
            return

        partition_args_by_id = {
            partition_id: _materialize_partition_args(
                signature_items, args, packed_metadata, partition_id
            )
            for partition_id in range(partition_count)
        }
        partition_plan = {
            "partition_count": partition_count,
            "partition_axis": int(packed_metadata.get("qemu_partition_axis", 0)),
            "partition_arg_indices": sorted(_get_partition_arg_indices(signature_items, packed_metadata)),
            "partition_arg_names": _parse_partition_json(
                packed_metadata.get("qemu_partition_arg_names_json", ""), []
            ),
            "dependencies": dependencies,
            "linkages": linkages,
        }
        _emit_runtime_artifact(
            packed_metadata,
            "partition_plan.json",
            json.dumps(partition_plan, indent=2),
            binary=False,
        )
        completed_partitions = set()
        for wave in _build_partition_waves(partition_count, dependencies):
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
                    )
                    for partition_id in wave
                ]
                for future in futures:
                    future.result()
            completed_partitions.update(wave)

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
