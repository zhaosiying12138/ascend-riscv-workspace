#!/usr/bin/env python3

import importlib.util
import json
import sys
import tempfile
import types
from pathlib import Path

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
CPU_DRIVER_PATH = REPO_ROOT / "triton-ascend" / "third_party" / "ascend" / "backend" / "cpu_driver.py"
UTILS_PATH = REPO_ROOT / "triton-ascend" / "third_party" / "ascend" / "backend" / "utils.py"


def _install_stub_modules():
    modules = {
        "triton": types.ModuleType("triton"),
        "triton.runtime": types.ModuleType("triton.runtime"),
        "triton.runtime.cache": types.ModuleType("triton.runtime.cache"),
        "triton.backends": types.ModuleType("triton.backends"),
        "triton.backends.compiler": types.ModuleType("triton.backends.compiler"),
        "triton.backends.ascend": types.ModuleType("triton.backends.ascend"),
        "triton.backends.ascend.backend_register": types.ModuleType("triton.backends.ascend.backend_register"),
        "triton.tools": types.ModuleType("triton.tools"),
        "triton.tools.get_ascend_devices": types.ModuleType("triton.tools.get_ascend_devices"),
        "pybind11": types.ModuleType("pybind11"),
    }
    modules["triton.runtime.cache"].get_cache_manager = (
        lambda *a, **k: types.SimpleNamespace(
            get_file=lambda name: None,
            put=lambda data, filename, binary=True: str(Path(tempfile.gettempdir()) / filename),
        )
    )
    modules["triton.runtime.cache"].get_dump_manager = (
        lambda *a, **k: types.SimpleNamespace(put=lambda *aa, **kk: None, cache_dir=tempfile.gettempdir())
    )
    modules["triton.backends.compiler"].GPUTarget = type("GPUTarget", (), {})
    modules["triton.backends.ascend.backend_register"].backend_strategy_registry = (
        types.SimpleNamespace(execute_func=lambda *a, **k: None)
    )
    modules["triton.tools.get_ascend_devices"].is_compile_on_910_95 = lambda: False
    for name, module in modules.items():
        sys.modules[name] = module


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_cpu_driver():
    _install_stub_modules()
    _load_module("triton.backends.ascend.utils", UTILS_PATH)
    return _load_module("triton.backends.ascend.cpu_driver", CPU_DRIVER_PATH)


def run_independent_partition_smoke(cpu_driver, artifact_root: Path):
    calls = []

    def fake_materialize(_elf_bytes, _packed_metadata):
        return "/tmp/fake.elf"

    def fake_launch(
        _elf_path,
        _signature_items,
        _packed_metadata,
        partition_args,
        partition_id,
        grid_x,
        grid_y,
        grid_z,
    ):
        calls.append((partition_id, grid_x, grid_y, grid_z))
        a, b, out = partition_args
        out.copy_(a + b)

    cpu_driver._materialize_prebuilt_elf = fake_materialize
    cpu_driver._launch_single_riscv_partition = fake_launch

    launcher = cpu_driver.make_riscv_qemu_launcher(
        [("a", "*fp32"), ("b", "*fp32"), ("out", "*fp32")],
        "kernel",
    )

    a = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    b = torch.full((4, 4), 2.0, dtype=torch.float32)
    out = torch.zeros_like(a)
    packed = {
        "hash": "partition_independent",
        "kernel_name": "kernel",
        "emit_artifacts_dir": str(artifact_root),
        "arg_descriptors": [
            {"name": "a", "arg_index": 0},
            {"name": "b", "arg_index": 1},
            {"name": "out", "arg_index": 2},
        ],
        "qemu_partition_workers": 2,
        "qemu_partition_axis": 0,
        "qemu_partition_arg_indices_json": json.dumps([0, 1, 2]),
        "qemu_partition_dependencies_json": json.dumps([]),
        "qemu_partition_linkages_json": json.dumps([]),
    }
    launcher(1, 1, 1, 0, b"elf", packed, None, None, None, a, b, out)
    assert calls == [(0, 1, 1, 1), (1, 1, 1, 1)], calls
    assert torch.allclose(out, a + b)
    plan = json.loads((artifact_root / "partition_independent" / "partition_plan.json").read_text())
    assert plan["partition_count"] == 2


def run_dependency_partition_smoke(cpu_driver, artifact_root: Path):
    calls = []

    def fake_materialize(_elf_bytes, _packed_metadata):
        return "/tmp/fake.elf"

    def fake_launch(
        _elf_path,
        _signature_items,
        _packed_metadata,
        partition_args,
        partition_id,
        grid_x,
        grid_y,
        grid_z,
    ):
        calls.append((partition_id, grid_x, grid_y, grid_z))
        a, b, out = partition_args
        out.copy_(a + b)

    cpu_driver._materialize_prebuilt_elf = fake_materialize
    cpu_driver._launch_single_riscv_partition = fake_launch

    launcher = cpu_driver.make_riscv_qemu_launcher(
        [("a", "*fp32"), ("b", "*fp32"), ("out", "*fp32")],
        "kernel",
    )

    a = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    b = torch.full((4, 4), 1.0, dtype=torch.float32)
    out = torch.zeros_like(a)
    packed = {
        "hash": "partition_dependency",
        "kernel_name": "kernel",
        "emit_artifacts_dir": str(artifact_root),
        "arg_descriptors": [
            {"name": "a", "arg_index": 0},
            {"name": "b", "arg_index": 1},
            {"name": "out", "arg_index": 2},
        ],
        "qemu_partition_workers": 2,
        "qemu_partition_axis": 0,
        "qemu_partition_arg_names_json": json.dumps(["a", "b", "out"]),
        "qemu_partition_dependencies_json": json.dumps([[0, 1]]),
        "qemu_partition_linkages_json": json.dumps(
            [
                {
                    "producer_partition": 0,
                    "producer_arg_index": 2,
                    "consumer_partition": 1,
                    "consumer_arg_index": 0,
                }
            ]
        ),
    }
    launcher(1, 1, 1, 0, b"elf", packed, None, None, None, a, b, out)
    assert calls == [(0, 1, 1, 1), (1, 1, 1, 1)], calls
    expected = torch.empty_like(a)
    expected[:2] = a[:2] + b[:2]
    expected[2:] = expected[:2] + b[2:]
    assert torch.allclose(out, expected)
    plan = json.loads((artifact_root / "partition_dependency" / "partition_plan.json").read_text())
    assert plan["dependencies"] == [[0, 1]]
    assert plan["partition_arg_names"] == ["a", "b", "out"]
    assert plan["linkages"][0]["consumer_partition"] == 1


def main():
    artifact_root = REPO_ROOT / "artifacts" / "partition-smoke"
    artifact_root.mkdir(parents=True, exist_ok=True)
    cpu_driver = _load_cpu_driver()
    run_independent_partition_smoke(cpu_driver, artifact_root)
    run_dependency_partition_smoke(cpu_driver, artifact_root)
    print("partitioned qemu smoke passed")


if __name__ == "__main__":
    main()
