import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import triton
import triton.language as tl
from triton.backends.driver import DriverBase


def test_is_lazy():
    from importlib import reload
    reload(sys.modules["triton.runtime.driver"])
    reload(sys.modules["triton.runtime"])
    mod = sys.modules[triton.runtime.driver.__module__]
    assert isinstance(triton.runtime.driver.active, getattr(mod, "LazyProxy"))
    assert triton.runtime.driver.active._obj is None
    utils = triton.runtime.driver.active.utils  # noqa: F841
    assert issubclass(triton.runtime.driver.active._obj.__class__, getattr(triton.backends.driver, "DriverBase"))


def test_create_driver_prefers_explicit_backend(monkeypatch):
    from triton.runtime import driver as runtime_driver

    class FakeCudaDriver(DriverBase):
        @classmethod
        def is_active(cls):
            return True

        def get_current_target(self):
            raise NotImplementedError

        def get_benchmarker(self):
            raise NotImplementedError

    class FakeAscendDriver(DriverBase):
        @classmethod
        def is_active(cls):
            return True

        def get_current_target(self):
            raise NotImplementedError

        def get_benchmarker(self):
            raise NotImplementedError

    monkeypatch.setattr(
        runtime_driver,
        "backends",
        {
            "cuda": SimpleNamespace(driver=FakeCudaDriver),
            "ascend": SimpleNamespace(driver=FakeAscendDriver),
        },
    )
    monkeypatch.setenv("TRITON_ACTIVE_BACKEND", "ascend")
    assert isinstance(runtime_driver._create_driver(), FakeAscendDriver)


def test_create_driver_cpu_mode_uses_ascend_backend(monkeypatch):
    from triton.runtime import driver as runtime_driver

    class FakeCudaDriver(DriverBase):
        @classmethod
        def is_active(cls):
            return True

        def get_current_target(self):
            raise NotImplementedError

        def get_benchmarker(self):
            raise NotImplementedError

    class FakeAscendDriver(DriverBase):
        @classmethod
        def is_active(cls):
            return True

        def get_current_target(self):
            raise NotImplementedError

        def get_benchmarker(self):
            raise NotImplementedError

    monkeypatch.setattr(
        runtime_driver,
        "backends",
        {
            "cuda": SimpleNamespace(driver=FakeCudaDriver),
            "ascend": SimpleNamespace(driver=FakeAscendDriver),
        },
    )
    monkeypatch.delenv("TRITON_ACTIVE_BACKEND", raising=False)
    monkeypatch.setenv("TRITON_CPU_BACKEND_ARCH", "riscv64-qemu")
    assert isinstance(runtime_driver._create_driver(), FakeAscendDriver)


def test_create_driver_still_raises_without_override(monkeypatch):
    from triton.runtime import driver as runtime_driver

    class FakeCudaDriver(DriverBase):
        @classmethod
        def is_active(cls):
            return True

        def get_current_target(self):
            raise NotImplementedError

        def get_benchmarker(self):
            raise NotImplementedError

    class FakeAscendDriver(DriverBase):
        @classmethod
        def is_active(cls):
            return True

        def get_current_target(self):
            raise NotImplementedError

        def get_benchmarker(self):
            raise NotImplementedError

    monkeypatch.setattr(
        runtime_driver,
        "backends",
        {
            "cuda": SimpleNamespace(driver=FakeCudaDriver),
            "ascend": SimpleNamespace(driver=FakeAscendDriver),
        },
    )
    monkeypatch.delenv("TRITON_ACTIVE_BACKEND", raising=False)
    monkeypatch.delenv("TRITON_CPU_BACKEND_ARCH", raising=False)
    with pytest.raises(RuntimeError, match="active drivers"):
        runtime_driver._create_driver()


def test_compiled_kernel_artifact_only_mode(monkeypatch, tmp_path):
    from triton.compiler.compiler import CompiledKernel

    metadata = {
        "cluster_dims": [1, 1, 1],
        "debug": False,
        "hash": "deadbeef",
        "name": "artifact_only cpu",
        "shared": 1,
        "stop_after_hivm": True,
        "target": {"backend": "cpu", "arch": "riscv64-qemu", "warp_size": 0},
    }
    meta_path = tmp_path / "kernel.json"
    hivm_path = tmp_path / "kernel.hivm"
    meta_path.write_text(json.dumps(metadata))
    hivm_path.write_text("module {}")
    metadata_group = {
        "kernel.json": str(meta_path),
        "kernel.hivm": str(hivm_path),
    }

    class FakeBackend:
        binary_ext = "cpuasm"

        def pack_metadata(self, metadata):
            return {"hash": metadata.hash}

    monkeypatch.setattr("triton.compiler.compiler.make_backend", lambda target: FakeBackend())
    kernel = CompiledKernel(SimpleNamespace(), metadata_group, "deadbeef")
    assert kernel.kernel is None
    with pytest.raises(RuntimeError, match="artifact-only mode"):
        kernel._init_handles()


def test_hivm_handoff_forwards_riscv_target_options(monkeypatch, tmp_path):
    from triton.backends.ascend import compiler as ascend_compiler

    recorded = {}

    def fake_check_call(cmd, *args, **kwargs):
        recorded["cmd"] = list(cmd)
        llvm_mlir_path = Path(cmd[cmd.index("--output-llvm-mlir") + 1])
        llvm_ir_path = Path(cmd[cmd.index("--output-llvm-ir") + 1])
        llvm_mlir_path.write_text(
            'module attributes {llvm.target_triple = "riscv64-unknown-linux-gnu"} {\n'
            '  llvm.func @kernel() attributes {target_cpu = "generic-rv64", '
            'target_features = #llvm.target_features<["+m", "+a", "+f", "+d", "+c", "+v", "+zfh", "+zvl128b"]>} {\n'
            "    llvm.return\n"
            "  }\n"
            "}\n"
        )
        llvm_ir_path.write_text(
            'target triple = "riscv64-unknown-linux-gnu"\n'
            'attributes #0 = { "target-cpu"="generic-rv64" '
            '"target-features"="+m,+a,+f,+d,+c,+v,+zfh,+zvl128b" }\n'
        )

    monkeypatch.setattr(ascend_compiler.subprocess, "check_call", fake_check_call)
    monkeypatch.setattr(ascend_compiler, "_get_ascendnpu_ir_hivm_tool_path", lambda: "/tmp/hivm_to_llvm.py")
    monkeypatch.setattr(ascend_compiler, "_get_bishengir_opt_path", lambda: "/tmp/bishengir-opt")
    monkeypatch.setattr(ascend_compiler, "_get_mlir_path", lambda *_: "/tmp/mlir-translate")

    opt = ascend_compiler.CPUOptions(
        target_triple="riscv64-unknown-linux-gnu",
        target_cpu="generic-rv64",
        target_features="+m,+a,+f,+d,+c,+v,+zfh,+zvl128b",
        target_abi="lp64d",
        target_data_layout="e-m:e-p:64:64-i64:64-i128:128-n32:64-S128",
        emit_artifacts_dir=str(tmp_path),
    )
    llvm_mlir = ascend_compiler.hivm_to_llvmmlir(
        "module {}",
        {"hash": "feedface"},
        opt,
    )

    assert "--target-cpu" in recorded["cmd"]
    assert recorded["cmd"][recorded["cmd"].index("--target-cpu") + 1] == "generic-rv64"
    assert "--target-features" in recorded["cmd"]
    assert (
        recorded["cmd"][recorded["cmd"].index("--target-features") + 1]
        == "+m,+a,+f,+d,+c,+v,+zfh,+zvl128b"
    )
    assert "--target-abi" in recorded["cmd"]
    assert recorded["cmd"][recorded["cmd"].index("--target-abi") + 1] == "lp64d"
    assert 'target_cpu = "generic-rv64"' in llvm_mlir


def test_cpu_options_default_qemu_stack_size_for_riscv(monkeypatch):
    from triton.backends.ascend import compiler as ascend_compiler

    monkeypatch.setenv("TRITON_CPU_BACKEND_ARCH", "riscv64-qemu")
    monkeypatch.delenv("TRITON_QEMU_STACK_SIZE", raising=False)

    opt = ascend_compiler.CPUOptions()

    assert opt.qemu_stack_size == 32 * 1024 * 1024


def test_bishengir_opt_prefers_pinned_workspace_build(monkeypatch, tmp_path):
    from triton.backends.ascend import compiler as ascend_compiler
    from triton.backends.ascend import utils as ascend_utils

    workspace_root = tmp_path / "workspace"
    pinned_bin = workspace_root / "build" / "ascendnpu-ir-pinned" / "bin"
    stale_bin = workspace_root / "build" / "ascendnpu-ir" / "bin"
    pinned_bin.mkdir(parents=True)
    stale_bin.mkdir(parents=True)

    pinned_opt = pinned_bin / "bishengir-opt"
    stale_opt = stale_bin / "bishengir-opt"
    pinned_opt.write_text("")
    stale_opt.write_text("")
    pinned_opt.chmod(0o755)
    stale_opt.chmod(0o755)

    fake_utils = workspace_root / "triton-ascend" / "third_party" / "ascend" / "backend" / "utils.py"
    fake_utils.parent.mkdir(parents=True)
    fake_utils.write_text("# test")

    monkeypatch.setattr(ascend_utils, "__file__", str(fake_utils))
    monkeypatch.delenv("TRITON_BISHENGIR_OPT_PATH", raising=False)
    monkeypatch.setattr(ascend_utils.shutil, "which", lambda _: str(stale_opt))

    assert ascend_compiler._get_bishengir_opt_path() == str(pinned_opt)


def test_bishengir_opt_override_requires_explicit_opt_in(monkeypatch, tmp_path):
    from triton.backends.ascend import compiler as ascend_compiler
    from triton.backends.ascend import utils as ascend_utils

    workspace_root = tmp_path / "workspace"
    pinned_bin = workspace_root / "build" / "ascendnpu-ir-pinned" / "bin"
    override_bin = tmp_path / "override" / "bin"
    pinned_bin.mkdir(parents=True)
    override_bin.mkdir(parents=True)

    pinned_opt = pinned_bin / "bishengir-opt"
    override_opt = override_bin / "bishengir-opt"
    pinned_opt.write_text("")
    override_opt.write_text("")
    pinned_opt.chmod(0o755)
    override_opt.chmod(0o755)

    fake_utils = workspace_root / "triton-ascend" / "third_party" / "ascend" / "backend" / "utils.py"
    fake_utils.parent.mkdir(parents=True)
    fake_utils.write_text("# test")

    monkeypatch.setattr(ascend_utils, "__file__", str(fake_utils))
    monkeypatch.setattr(ascend_utils.shutil, "which", lambda _: None)
    monkeypatch.setenv("TRITON_BISHENGIR_OPT_PATH", str(override_opt))
    monkeypatch.delenv("TRITON_ALLOW_LLVM_BASELINE_OVERRIDE", raising=False)

    assert ascend_compiler._get_bishengir_opt_path() == str(pinned_opt)

    monkeypatch.setenv("TRITON_ALLOW_LLVM_BASELINE_OVERRIDE", "1")

    assert ascend_compiler._get_bishengir_opt_path() == str(override_opt)


def test_mlir_path_prefers_pinned_workspace_build(monkeypatch, tmp_path):
    from triton.backends.ascend import utils as ascend_utils

    workspace_root = tmp_path / "workspace"
    mlir_tool = workspace_root / "build" / "ascendnpu-ir-pinned" / "tools" / "mlir" / "tools" / "mlir-opt"
    mlir_tool.parent.mkdir(parents=True)
    mlir_tool.write_text("")
    mlir_tool.chmod(0o755)

    fake_utils = workspace_root / "triton-ascend" / "third_party" / "ascend" / "backend" / "utils.py"
    fake_utils.parent.mkdir(parents=True)
    fake_utils.write_text("# test")

    monkeypatch.setattr(ascend_utils, "__file__", str(fake_utils))
    monkeypatch.delenv("MLIR_ROOT", raising=False)

    assert ascend_utils._get_mlir_path("bin", "mlir-opt") == str(mlir_tool)


def test_mlir_path_override_requires_explicit_opt_in(monkeypatch, tmp_path):
    from triton.backends.ascend import utils as ascend_utils

    workspace_root = tmp_path / "workspace"
    pinned_tool = workspace_root / "build" / "ascendnpu-ir-pinned" / "tools" / "mlir" / "tools" / "mlir-opt"
    override_root = tmp_path / "override"
    override_tool = override_root / "bin" / "mlir-opt"
    pinned_tool.parent.mkdir(parents=True)
    override_tool.parent.mkdir(parents=True)
    pinned_tool.write_text("")
    override_tool.write_text("")
    pinned_tool.chmod(0o755)
    override_tool.chmod(0o755)

    fake_utils = workspace_root / "triton-ascend" / "third_party" / "ascend" / "backend" / "utils.py"
    fake_utils.parent.mkdir(parents=True)
    fake_utils.write_text("# test")

    monkeypatch.setattr(ascend_utils, "__file__", str(fake_utils))
    monkeypatch.setenv("MLIR_ROOT", str(override_root))
    monkeypatch.delenv("TRITON_ALLOW_LLVM_BASELINE_OVERRIDE", raising=False)

    assert ascend_utils._get_mlir_path("bin", "mlir-opt") == str(pinned_tool)

    monkeypatch.setenv("TRITON_ALLOW_LLVM_BASELINE_OVERRIDE", "1")

    assert ascend_utils._get_mlir_path("bin", "mlir-opt") == str(override_tool)


def test_guest_memref_copy_repair_fixes_corrupt_public_descriptor():
    from triton.backends.ascend import cpu_driver as ascend_cpu_driver

    assert ascend_cpu_driver._guest_memref_copy_repair_strides(
        [128, 64],
        [0, 140331743957360],
        2,
        alloc_size=16384,
        alloc_offset=0,
    ) == [64, 1]


def test_guest_memref_copy_repair_preserves_valid_strided_destination():
    from triton.backends.ascend import cpu_driver as ascend_cpu_driver

    assert ascend_cpu_driver._guest_memref_required_bytes_from_data_ptr([128, 64], [128, 1], 2) == 32640
    assert ascend_cpu_driver._guest_memref_copy_repair_strides(
        [128, 64],
        [128, 1],
        2,
        alloc_size=32832,
        alloc_offset=0,
    ) is None


def test_guest_memref_copy_repair_fixes_overflowing_positive_stride():
    from triton.backends.ascend import cpu_driver as ascend_cpu_driver

    assert ascend_cpu_driver._guest_memref_copy_repair_strides(
        [128, 64],
        [128, 1],
        2,
        alloc_size=16448,
        alloc_offset=0,
    ) == [64, 1]


def test_guest_malloc_return_site_rewrite_matches_second_head_zero_fill_skip():
    from triton.backends.ascend import cpu_driver as ascend_cpu_driver

    assert ascend_cpu_driver._guest_malloc_return_site_rewrite(32832, 0x1314C) == {
        "caller_ra": 0x1314C,
        "size": 32832,
        "resume_ra": 0x131B8,
        "raw_slot_offset": -472,
        "aligned_slot_offset": -144,
    }
    assert ascend_cpu_driver._guest_malloc_return_site_rewrite(32832, 0x15BB2) == {
        "caller_ra": 0x15BB2,
        "size": 32832,
        "resume_ra": 0x15C26,
        "raw_slot_offset": -472,
        "aligned_slot_offset": -144,
    }
    assert ascend_cpu_driver._guest_malloc_return_site_rewrite(32832, 0x13BAC) == {
        "caller_ra": 0x13BAC,
        "size": 32832,
        "resume_ra": 0x13C06,
        "raw_slot_offset": -568,
        "aligned_slot_offset": -216,
    }
    assert ascend_cpu_driver._guest_malloc_return_site_rewrite(65600, 0x13BAC) is None
    assert ascend_cpu_driver._guest_malloc_return_site_rewrite(32832, 0x13A94) is None


def test_qemu_success_artifacts_require_explicit_opt_in(monkeypatch, tmp_path):
    from triton.backends.ascend import cpu_driver as ascend_cpu_driver

    def fake_run(cmd, capture_output, text, env=None):
        assert capture_output is True
        assert text is True
        return SimpleNamespace(returncode=0, stdout="guest-stdout", stderr="guest-stderr")

    monkeypatch.setattr(ascend_cpu_driver.subprocess, "run", fake_run)

    signature_items = [("a", "*fp16"), ("out", "*fp16")]
    a = torch.arange(4, dtype=torch.float16)
    out = torch.zeros_like(a)

    disabled_metadata = {
        "hash": "success-disabled",
        "emit_artifacts_dir": str(tmp_path / "disabled"),
        "qemu_executable": "fake-qemu",
    }
    monkeypatch.delenv("TRITON_QEMU_SAVE_SUCCESS_ARTIFACTS", raising=False)
    ascend_cpu_driver._launch_single_riscv_partition(
        "/tmp/fake.elf", signature_items, disabled_metadata, (a, out), 0, 1, 1, 1
    )
    disabled_artifact_dir = tmp_path / "disabled" / "success-disabled"
    assert not (disabled_artifact_dir / "partition0_qemu_success_command.json").exists()

    enabled_metadata = {
        "hash": "success-enabled",
        "emit_artifacts_dir": str(tmp_path / "enabled"),
        "qemu_executable": "fake-qemu",
    }
    monkeypatch.setenv("TRITON_QEMU_SAVE_SUCCESS_ARTIFACTS", "1")
    ascend_cpu_driver._launch_single_riscv_partition(
        "/tmp/fake.elf", signature_items, enabled_metadata, (a, out), 0, 1, 1, 1
    )
    enabled_artifact_dir = tmp_path / "enabled" / "success-enabled"
    assert (enabled_artifact_dir / "partition0_qemu_success_command.json").is_file()
    assert (enabled_artifact_dir / "partition0_qemu_success_meta.bin").is_file()
    assert (enabled_artifact_dir / "partition0_qemu_success_partition0_arg0.bin").is_file()
    assert (enabled_artifact_dir / "partition0_qemu_success_partition0_arg1.bin").is_file()
    assert (enabled_artifact_dir / "partition0_qemu_success_stdout.txt").read_text() == "guest-stdout"
    assert (enabled_artifact_dir / "partition0_qemu_success_stderr.txt").read_text() == "guest-stderr"


def test_qemu_launcher_sets_riscv_stack_size_when_metadata_requests_it(monkeypatch):
    from triton.backends.ascend import cpu_driver as ascend_cpu_driver

    captured = {}

    def fake_run(cmd, capture_output, text, env=None):
        captured["cmd"] = cmd
        captured["env"] = dict(env or {})
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(ascend_cpu_driver.subprocess, "run", fake_run)
    monkeypatch.delenv("QEMU_STACK_SIZE", raising=False)

    signature_items = [("a", "*fp16"), ("out", "*fp16")]
    a = torch.arange(4, dtype=torch.float16)
    out = torch.zeros_like(a)
    metadata = {
        "qemu_executable": "fake-qemu",
        "qemu_stack_size": 33554432,
    }

    ascend_cpu_driver._launch_single_riscv_partition(
        "/tmp/fake.elf", signature_items, metadata, (a, out), 0, 1, 1, 1
    )

    assert captured["cmd"][0] == "fake-qemu"
    assert captured["env"]["QEMU_STACK_SIZE"] == "33554432"


def _make_partition_test_metadata(
    tmp_path,
    *,
    hash_value="partitionhash",
    arg_names=None,
    dependencies=None,
    linkages=None,
    workers=2,
    axis=0,
    arg_indices_json="",
):
    arg_names = arg_names if arg_names is not None else ["Q", "K", "V", "Out", "Lse", "TMP"]
    dependencies = dependencies if dependencies is not None else []
    linkages = linkages if linkages is not None else []
    return {
        "hash": hash_value,
        "emit_artifacts_dir": str(tmp_path),
        "qemu_partition_workers": workers,
        "qemu_partition_axis": axis,
        "qemu_partition_arg_indices_json": arg_indices_json,
        "qemu_partition_arg_names_json": json.dumps(arg_names),
        "qemu_partition_dependencies_json": json.dumps(dependencies),
        "qemu_partition_linkages_json": json.dumps(linkages),
        "arg_names": ["Q", "K", "V", "Out", "Lse", "TMP", "nheads"],
        "arg_descriptors": [
            {"arg_index": 0, "name": "Q", "kind": "tensor"},
            {"arg_index": 1, "name": "K", "kind": "tensor"},
            {"arg_index": 2, "name": "V", "kind": "tensor"},
            {"arg_index": 3, "name": "Out", "kind": "tensor"},
            {"arg_index": 4, "name": "Lse", "kind": "tensor"},
            {"arg_index": 5, "name": "TMP", "kind": "tensor"},
            {"arg_index": 6, "name": "nheads", "kind": "scalar"},
        ],
    }


def _make_partition_test_inputs():
    q = torch.zeros((1, 128, 2, 64), dtype=torch.float16)
    k = torch.zeros((1, 128, 2, 64), dtype=torch.float16)
    v = torch.zeros((1, 128, 2, 64), dtype=torch.float16)
    out = torch.zeros((1, 128, 2, 64), dtype=torch.float16)
    lse = torch.zeros((1, 2, 128), dtype=torch.float32)
    tmp = torch.zeros((1, 2, 128), dtype=torch.float32)
    return [q, k, v, out, lse, tmp, 2]


def test_partition_plan_uses_per_argument_axes_and_local_grid_y(monkeypatch, tmp_path):
    from triton.backends.ascend import cpu_driver as ascend_cpu_driver

    signature_items = [
        ("Q", "*fp16"),
        ("K", "*fp16"),
        ("V", "*fp16"),
        ("Out", "*fp16"),
        ("Lse", "*fp32"),
        ("TMP", "*fp32"),
        ("nheads", "i32"),
    ]
    packed_metadata = _make_partition_test_metadata(tmp_path)
    launch_calls = []

    monkeypatch.setattr(ascend_cpu_driver, "_materialize_prebuilt_elf", lambda *_: "/tmp/fake.elf")

    def fake_launch(elf_path, signature_items_arg, packed_metadata_arg, args, partition_id, grid_x, grid_y, grid_z):
        launch_calls.append(
            {
                "partition_id": partition_id,
                "grid": (grid_x, grid_y, grid_z),
                "q_shape": list(args[0].shape),
                "lse_shape": list(args[4].shape),
                "local_nheads": args[6],
            }
        )

    monkeypatch.setattr(ascend_cpu_driver, "_launch_single_riscv_partition", fake_launch)

    launcher = ascend_cpu_driver.make_riscv_qemu_launcher(signature_items, "_fwd_kernel")
    launcher(1, 2, 1, None, b"elf", packed_metadata, None, None, None, *_make_partition_test_inputs())

    partition_plan = json.loads((tmp_path / packed_metadata["hash"] / "partition_plan.json").read_text())
    assert partition_plan["original_grid"] == [1, 2, 1]
    assert [worker["launch_grid"] for worker in partition_plan["workers"]] == [[1, 1, 1], [1, 1, 1]]
    worker0_slices = {entry["name"]: entry for entry in partition_plan["workers"][0]["arg_slices"]}
    worker1_slices = {entry["name"]: entry for entry in partition_plan["workers"][1]["arg_slices"]}
    assert worker0_slices["Q"]["axis"] == 2
    assert worker0_slices["Q"]["slice_start"] == 0
    assert worker0_slices["Q"]["slice_size"] == 1
    assert worker1_slices["Q"]["slice_start"] == 1
    assert worker0_slices["Lse"]["axis"] == 1
    assert worker0_slices["Lse"]["slice_size"] == 1
    assert [call["grid"] for call in sorted(launch_calls, key=lambda item: item["partition_id"])] == [
        (1, 1, 1),
        (1, 1, 1),
    ]
    assert all(call["q_shape"] == [1, 128, 1, 64] for call in launch_calls)
    assert all(call["lse_shape"] == [1, 1, 128] for call in launch_calls)
    assert all(call["local_nheads"] == 1 for call in launch_calls)


def test_partition_plan_rewrites_head_axis_stride_scalars_for_contiguous_staging():
    from triton.backends.ascend import cpu_driver as ascend_cpu_driver

    signature_items = [
        ("Q", "*fp16"),
        ("K", "*fp16"),
        ("V", "*fp16"),
        ("Out", "*fp16"),
        ("Lse", "*fp32"),
        ("TMP", "*fp32"),
        ("stride_qb", "i32"),
        ("stride_qh", "i32"),
        ("stride_qm", "i32"),
        ("stride_kb", "i32"),
        ("stride_kh", "i32"),
        ("stride_kn", "i32"),
        ("stride_vb", "i32"),
        ("stride_vh", "i32"),
        ("stride_vn", "i32"),
        ("stride_ob", "i32"),
        ("stride_oh", "i32"),
        ("stride_om", "i32"),
        ("nheads", "i32"),
    ]
    packed_metadata = {
        "qemu_partition_workers": 2,
        "qemu_partition_axis": 0,
        "qemu_partition_arg_names_json": json.dumps(["Q", "K", "V", "Out", "Lse", "TMP"]),
        "arg_descriptors": [
            {"arg_index": 0, "name": "Q", "kind": "tensor"},
            {"arg_index": 1, "name": "K", "kind": "tensor"},
            {"arg_index": 2, "name": "V", "kind": "tensor"},
            {"arg_index": 3, "name": "Out", "kind": "tensor"},
            {"arg_index": 4, "name": "Lse", "kind": "tensor"},
            {"arg_index": 5, "name": "TMP", "kind": "tensor"},
            {"arg_index": 6, "name": "stride_qb", "kind": "scalar"},
            {"arg_index": 7, "name": "stride_qh", "kind": "scalar"},
            {"arg_index": 8, "name": "stride_qm", "kind": "scalar"},
            {"arg_index": 9, "name": "stride_kb", "kind": "scalar"},
            {"arg_index": 10, "name": "stride_kh", "kind": "scalar"},
            {"arg_index": 11, "name": "stride_kn", "kind": "scalar"},
            {"arg_index": 12, "name": "stride_vb", "kind": "scalar"},
            {"arg_index": 13, "name": "stride_vh", "kind": "scalar"},
            {"arg_index": 14, "name": "stride_vn", "kind": "scalar"},
            {"arg_index": 15, "name": "stride_ob", "kind": "scalar"},
            {"arg_index": 16, "name": "stride_oh", "kind": "scalar"},
            {"arg_index": 17, "name": "stride_om", "kind": "scalar"},
            {"arg_index": 18, "name": "nheads", "kind": "scalar"},
        ],
    }

    q, k, v, out, lse, tmp, _ = _make_partition_test_inputs()
    args = [
        q,
        k,
        v,
        out,
        lse,
        tmp,
        int(q.stride(0)),
        int(q.stride(2)),
        int(q.stride(1)),
        int(k.stride(0)),
        int(k.stride(2)),
        int(k.stride(1)),
        int(v.stride(0)),
        int(v.stride(2)),
        int(v.stride(1)),
        int(out.stride(0)),
        int(out.stride(2)),
        int(out.stride(1)),
        2,
    ]

    partition_args_by_id, partition_plan = ascend_cpu_driver._build_partition_execution_plan(
        signature_items, args, packed_metadata, 1, 2, 1
    )

    assert partition_plan["workers"][0]["local_nheads"] == 1
    assert partition_plan["workers"][1]["local_nheads"] == 1
    assert partition_args_by_id[0][6:9] == [8192, 64, 64]
    assert partition_args_by_id[0][9:12] == [8192, 64, 64]
    assert partition_args_by_id[0][12:15] == [8192, 64, 64]
    assert partition_args_by_id[0][15:18] == [8192, 64, 64]
    assert partition_args_by_id[1][6:9] == [8192, 64, 64]
    assert partition_args_by_id[1][9:12] == [8192, 64, 64]
    assert partition_args_by_id[1][12:15] == [8192, 64, 64]
    assert partition_args_by_id[1][15:18] == [8192, 64, 64]
    assert partition_args_by_id[0][18] == 1
    assert partition_args_by_id[1][18] == 1


def test_partition_rejection_artifact_is_emitted_before_raise(monkeypatch, tmp_path):
    from triton.backends.ascend import cpu_driver as ascend_cpu_driver

    signature_items = [
        ("Q", "*fp16"),
        ("nheads", "i32"),
    ]
    packed_metadata = _make_partition_test_metadata(
        tmp_path,
        hash_value="rejecthash",
        arg_names=["Missing"],
    )

    monkeypatch.setattr(ascend_cpu_driver, "_materialize_prebuilt_elf", lambda *_: "/tmp/fake.elf")

    launcher = ascend_cpu_driver.make_riscv_qemu_launcher(signature_items, "_fwd_kernel")
    with pytest.raises(RuntimeError, match="Unknown partition arg names"):
        launcher(1, 2, 1, None, b"elf", packed_metadata, None, None, None, torch.zeros((1, 128, 2, 64)), 2)

    rejection = json.loads((tmp_path / "rejecthash" / "partition_rejection.json").read_text())
    assert rejection["code"] == "unknown_partition_arg_names"
    assert rejection["partition_count"] == 2
    assert rejection["details"]["missing"] == ["Missing"]


def test_partition_dependency_cycle_emits_rejection_artifact(monkeypatch, tmp_path):
    from triton.backends.ascend import cpu_driver as ascend_cpu_driver

    signature_items = [
        ("Q", "*fp16"),
        ("K", "*fp16"),
        ("V", "*fp16"),
        ("Out", "*fp16"),
        ("Lse", "*fp32"),
        ("TMP", "*fp32"),
        ("nheads", "i32"),
    ]
    packed_metadata = _make_partition_test_metadata(
        tmp_path,
        hash_value="cyclehash",
        dependencies=[[0, 1], [1, 0]],
    )

    monkeypatch.setattr(ascend_cpu_driver, "_materialize_prebuilt_elf", lambda *_: "/tmp/fake.elf")
    monkeypatch.setattr(ascend_cpu_driver, "_launch_single_riscv_partition", lambda *args, **kwargs: None)

    launcher = ascend_cpu_driver.make_riscv_qemu_launcher(signature_items, "_fwd_kernel")
    with pytest.raises(RuntimeError, match="contains a cycle"):
        launcher(1, 2, 1, None, b"elf", packed_metadata, None, None, None, *_make_partition_test_inputs())

    rejection = json.loads((tmp_path / "cyclehash" / "partition_rejection.json").read_text())
    assert rejection["code"] == "partition_dependency_cycle"
    assert rejection["dependencies"] == [[0, 1], [1, 0]]


def test_partition_ordered_linkage_copies_into_consumer_wave(monkeypatch, tmp_path):
    from triton.backends.ascend import cpu_driver as ascend_cpu_driver

    signature_items = [
        ("Q", "*fp16"),
        ("K", "*fp16"),
        ("V", "*fp16"),
        ("Out", "*fp16"),
        ("Lse", "*fp32"),
        ("TMP", "*fp32"),
        ("nheads", "i32"),
    ]
    packed_metadata = _make_partition_test_metadata(
        tmp_path,
        hash_value="orderedlinkhash",
        dependencies=[[0, 1]],
        linkages=[
            {
                "producer_partition": 0,
                "consumer_partition": 1,
                "producer_arg_index": 0,
                "consumer_arg_index": 0,
            }
        ],
    )

    q, k, v, out, lse, tmp, nheads = _make_partition_test_inputs()
    q[:, :, 0, :] = 1
    q[:, :, 1, :] = 2
    launch_calls = []

    monkeypatch.setattr(ascend_cpu_driver, "_materialize_prebuilt_elf", lambda *_: "/tmp/fake.elf")

    def fake_launch(elf_path, signature_items_arg, packed_metadata_arg, args, partition_id, grid_x, grid_y, grid_z):
        launch_calls.append(
            {
                "partition_id": partition_id,
                "q_sum": float(args[0].sum().item()),
                "grid": (grid_x, grid_y, grid_z),
            }
        )

    monkeypatch.setattr(ascend_cpu_driver, "_launch_single_riscv_partition", fake_launch)

    launcher = ascend_cpu_driver.make_riscv_qemu_launcher(signature_items, "_fwd_kernel")
    launcher(1, 2, 1, None, b"elf", packed_metadata, None, None, None, q, k, v, out, lse, tmp, nheads)

    launches = sorted(launch_calls, key=lambda item: item["partition_id"])
    assert launches[0]["q_sum"] == pytest.approx(8192.0)
    assert launches[1]["q_sum"] == pytest.approx(8192.0)

    partition_plan = json.loads((tmp_path / "orderedlinkhash" / "partition_plan.json").read_text())
    assert partition_plan["dependencies"] == [[0, 1]]
    assert partition_plan["linkages"] == [
        {
            "producer_partition": 0,
            "consumer_partition": 1,
            "producer_arg_index": 0,
            "consumer_arg_index": 0,
        }
    ]
    assert partition_plan["workers"][1]["dependencies"] == [0]


def test_partition_same_wave_linkage_emits_rejection_artifact(monkeypatch, tmp_path):
    from triton.backends.ascend import cpu_driver as ascend_cpu_driver

    signature_items = [
        ("Q", "*fp16"),
        ("K", "*fp16"),
        ("V", "*fp16"),
        ("Out", "*fp16"),
        ("Lse", "*fp32"),
        ("TMP", "*fp32"),
        ("nheads", "i32"),
    ]
    packed_metadata = _make_partition_test_metadata(
        tmp_path,
        hash_value="samewavehash",
        linkages=[
            {
                "producer_partition": 0,
                "consumer_partition": 1,
                "producer_arg_index": 0,
                "consumer_arg_index": 0,
            }
        ],
    )

    monkeypatch.setattr(ascend_cpu_driver, "_materialize_prebuilt_elf", lambda *_: "/tmp/fake.elf")
    monkeypatch.setattr(ascend_cpu_driver, "_launch_single_riscv_partition", lambda *args, **kwargs: None)

    launcher = ascend_cpu_driver.make_riscv_qemu_launcher(signature_items, "_fwd_kernel")
    with pytest.raises(RuntimeError, match="producer wave to complete before the consumer wave"):
        launcher(1, 2, 1, None, b"elf", packed_metadata, None, None, None, *_make_partition_test_inputs())

    rejection = json.loads((tmp_path / "samewavehash" / "partition_rejection.json").read_text())
    assert rejection["code"] == "unordered_partition_linkage"


def test_partition_reverse_wave_linkage_emits_rejection_artifact(monkeypatch, tmp_path):
    from triton.backends.ascend import cpu_driver as ascend_cpu_driver

    signature_items = [
        ("Q", "*fp16"),
        ("K", "*fp16"),
        ("V", "*fp16"),
        ("Out", "*fp16"),
        ("Lse", "*fp32"),
        ("TMP", "*fp32"),
        ("nheads", "i32"),
    ]
    packed_metadata = _make_partition_test_metadata(
        tmp_path,
        hash_value="reversewavehash",
        dependencies=[[1, 0]],
        linkages=[
            {
                "producer_partition": 0,
                "consumer_partition": 1,
                "producer_arg_index": 0,
                "consumer_arg_index": 0,
            }
        ],
    )

    monkeypatch.setattr(ascend_cpu_driver, "_materialize_prebuilt_elf", lambda *_: "/tmp/fake.elf")
    monkeypatch.setattr(ascend_cpu_driver, "_launch_single_riscv_partition", lambda *args, **kwargs: None)

    launcher = ascend_cpu_driver.make_riscv_qemu_launcher(signature_items, "_fwd_kernel")
    with pytest.raises(RuntimeError, match="producer wave to complete before the consumer wave"):
        launcher(1, 2, 1, None, b"elf", packed_metadata, None, None, None, *_make_partition_test_inputs())

    rejection = json.loads((tmp_path / "reversewavehash" / "partition_rejection.json").read_text())
    assert rejection["code"] == "unordered_partition_linkage"


def test_partition_negative_linkage_arg_emits_rejection_artifact(monkeypatch, tmp_path):
    from triton.backends.ascend import cpu_driver as ascend_cpu_driver

    signature_items = [
        ("Q", "*fp16"),
        ("K", "*fp16"),
        ("V", "*fp16"),
        ("Out", "*fp16"),
        ("Lse", "*fp32"),
        ("TMP", "*fp32"),
        ("nheads", "i32"),
    ]
    packed_metadata = _make_partition_test_metadata(
        tmp_path,
        hash_value="neglinkhash",
        dependencies=[[0, 1]],
        linkages=[
            {
                "producer_partition": 0,
                "consumer_partition": 1,
                "producer_arg_index": -2,
                "consumer_arg_index": -2,
            }
        ],
    )

    monkeypatch.setattr(ascend_cpu_driver, "_materialize_prebuilt_elf", lambda *_: "/tmp/fake.elf")
    monkeypatch.setattr(ascend_cpu_driver, "_launch_single_riscv_partition", lambda *args, **kwargs: None)

    launcher = ascend_cpu_driver.make_riscv_qemu_launcher(signature_items, "_fwd_kernel")
    with pytest.raises(RuntimeError, match="must be non-negative"):
        launcher(1, 2, 1, None, b"elf", packed_metadata, None, None, None, *_make_partition_test_inputs())

    rejection = json.loads((tmp_path / "neglinkhash" / "partition_rejection.json").read_text())
    assert rejection["code"] == "invalid_partition_linkage_record"
    assert rejection["details"]["field"] == "producer_arg_index"


def test_partition_malformed_dependency_emits_rejection_artifact(monkeypatch, tmp_path):
    from triton.backends.ascend import cpu_driver as ascend_cpu_driver

    signature_items = [
        ("Q", "*fp16"),
        ("K", "*fp16"),
        ("V", "*fp16"),
        ("Out", "*fp16"),
        ("Lse", "*fp32"),
        ("TMP", "*fp32"),
        ("nheads", "i32"),
    ]
    packed_metadata = _make_partition_test_metadata(
        tmp_path,
        hash_value="malformeddephash",
        dependencies=[[0]],
    )

    monkeypatch.setattr(ascend_cpu_driver, "_materialize_prebuilt_elf", lambda *_: "/tmp/fake.elf")
    monkeypatch.setattr(ascend_cpu_driver, "_launch_single_riscv_partition", lambda *args, **kwargs: None)

    launcher = ascend_cpu_driver.make_riscv_qemu_launcher(signature_items, "_fwd_kernel")
    with pytest.raises(RuntimeError, match="2-element integer pairs"):
        launcher(1, 2, 1, None, b"elf", packed_metadata, None, None, None, *_make_partition_test_inputs())

    rejection = json.loads((tmp_path / "malformeddephash" / "partition_rejection.json").read_text())
    assert rejection["code"] == "invalid_partition_dependency_record"


def test_partition_malformed_linkage_emits_rejection_artifact(monkeypatch, tmp_path):
    from triton.backends.ascend import cpu_driver as ascend_cpu_driver

    signature_items = [
        ("Q", "*fp16"),
        ("K", "*fp16"),
        ("V", "*fp16"),
        ("Out", "*fp16"),
        ("Lse", "*fp32"),
        ("TMP", "*fp32"),
        ("nheads", "i32"),
    ]
    packed_metadata = _make_partition_test_metadata(
        tmp_path,
        hash_value="malformedlinkhash",
        dependencies=[[0, 1]],
        linkages=[
            {
                "consumer_partition": 1,
                "producer_arg_index": 0,
                "consumer_arg_index": 0,
            }
        ],
    )

    monkeypatch.setattr(ascend_cpu_driver, "_materialize_prebuilt_elf", lambda *_: "/tmp/fake.elf")
    monkeypatch.setattr(ascend_cpu_driver, "_launch_single_riscv_partition", lambda *args, **kwargs: None)

    launcher = ascend_cpu_driver.make_riscv_qemu_launcher(signature_items, "_fwd_kernel")
    with pytest.raises(RuntimeError, match="missing required fields"):
        launcher(1, 2, 1, None, b"elf", packed_metadata, None, None, None, *_make_partition_test_inputs())

    rejection = json.loads((tmp_path / "malformedlinkhash" / "partition_rejection.json").read_text())
    assert rejection["code"] == "invalid_partition_linkage_record"
    assert rejection["details"]["missing_fields"] == ["producer_partition"]


def test_partition_non_integer_worker_emits_rejection_artifact(monkeypatch, tmp_path):
    from triton.backends.ascend import cpu_driver as ascend_cpu_driver

    signature_items = [
        ("Q", "*fp16"),
        ("K", "*fp16"),
        ("V", "*fp16"),
        ("Out", "*fp16"),
        ("Lse", "*fp32"),
        ("TMP", "*fp32"),
        ("nheads", "i32"),
    ]
    packed_metadata = _make_partition_test_metadata(
        tmp_path,
        hash_value="stringworkerhash",
        workers="two",
    )
    launch_calls = []

    monkeypatch.setattr(ascend_cpu_driver, "_materialize_prebuilt_elf", lambda *_: "/tmp/fake.elf")
    monkeypatch.setattr(
        ascend_cpu_driver,
        "_launch_single_riscv_partition",
        lambda *args, **kwargs: launch_calls.append((args, kwargs)),
    )

    launcher = ascend_cpu_driver.make_riscv_qemu_launcher(signature_items, "_fwd_kernel")
    with pytest.raises(RuntimeError, match="qemu_partition_workers"):
        launcher(1, 2, 1, None, b"elf", packed_metadata, None, None, None, *_make_partition_test_inputs())

    rejection = json.loads((tmp_path / "stringworkerhash" / "partition_rejection.json").read_text())
    assert rejection["code"] == "invalid_partition_worker_count"
    assert rejection["partition_count"] is None
    assert rejection["partition_count_raw"] == "two"
    assert launch_calls == []


def test_partition_zero_worker_emits_rejection_artifact_without_launch(monkeypatch, tmp_path):
    from triton.backends.ascend import cpu_driver as ascend_cpu_driver

    signature_items = [
        ("Q", "*fp16"),
        ("K", "*fp16"),
        ("V", "*fp16"),
        ("Out", "*fp16"),
        ("Lse", "*fp32"),
        ("TMP", "*fp32"),
        ("nheads", "i32"),
    ]
    packed_metadata = _make_partition_test_metadata(
        tmp_path,
        hash_value="zeroworkerhash",
        workers=0,
    )
    launch_calls = []

    monkeypatch.setattr(ascend_cpu_driver, "_materialize_prebuilt_elf", lambda *_: "/tmp/fake.elf")
    monkeypatch.setattr(
        ascend_cpu_driver,
        "_launch_single_riscv_partition",
        lambda *args, **kwargs: launch_calls.append((args, kwargs)),
    )

    launcher = ascend_cpu_driver.make_riscv_qemu_launcher(signature_items, "_fwd_kernel")
    with pytest.raises(RuntimeError, match="at least 1"):
        launcher(1, 2, 1, None, b"elf", packed_metadata, None, None, None, *_make_partition_test_inputs())

    rejection = json.loads((tmp_path / "zeroworkerhash" / "partition_rejection.json").read_text())
    assert rejection["code"] == "invalid_partition_worker_count"
    assert rejection["partition_count"] == 0
    assert rejection["details"]["value"] == 0
    assert launch_calls == []


def test_partition_negative_worker_emits_rejection_artifact_without_launch(monkeypatch, tmp_path):
    from triton.backends.ascend import cpu_driver as ascend_cpu_driver

    signature_items = [
        ("Q", "*fp16"),
        ("K", "*fp16"),
        ("V", "*fp16"),
        ("Out", "*fp16"),
        ("Lse", "*fp32"),
        ("TMP", "*fp32"),
        ("nheads", "i32"),
    ]
    packed_metadata = _make_partition_test_metadata(
        tmp_path,
        hash_value="negworkerhash",
        workers=-1,
    )
    launch_calls = []

    monkeypatch.setattr(ascend_cpu_driver, "_materialize_prebuilt_elf", lambda *_: "/tmp/fake.elf")
    monkeypatch.setattr(
        ascend_cpu_driver,
        "_launch_single_riscv_partition",
        lambda *args, **kwargs: launch_calls.append((args, kwargs)),
    )

    launcher = ascend_cpu_driver.make_riscv_qemu_launcher(signature_items, "_fwd_kernel")
    with pytest.raises(RuntimeError, match="at least 1"):
        launcher(1, 2, 1, None, b"elf", packed_metadata, None, None, None, *_make_partition_test_inputs())

    rejection = json.loads((tmp_path / "negworkerhash" / "partition_rejection.json").read_text())
    assert rejection["code"] == "invalid_partition_worker_count"
    assert rejection["partition_count"] == -1
    assert rejection["details"]["value"] == -1
    assert launch_calls == []


def test_partition_malformed_arg_indices_emit_rejection_artifact(monkeypatch, tmp_path):
    from triton.backends.ascend import cpu_driver as ascend_cpu_driver

    signature_items = [
        ("Q", "*fp16"),
        ("K", "*fp16"),
        ("V", "*fp16"),
        ("Out", "*fp16"),
        ("Lse", "*fp32"),
        ("TMP", "*fp32"),
        ("nheads", "i32"),
    ]
    packed_metadata = _make_partition_test_metadata(
        tmp_path,
        hash_value="badindiceshash",
        arg_names=[],
        arg_indices_json=json.dumps(["abc"]),
    )

    monkeypatch.setattr(ascend_cpu_driver, "_materialize_prebuilt_elf", lambda *_: "/tmp/fake.elf")
    monkeypatch.setattr(ascend_cpu_driver, "_launch_single_riscv_partition", lambda *args, **kwargs: None)

    launcher = ascend_cpu_driver.make_riscv_qemu_launcher(signature_items, "_fwd_kernel")
    with pytest.raises(RuntimeError, match="non-negative JSON integer"):
        launcher(1, 2, 1, None, b"elf", packed_metadata, None, None, None, *_make_partition_test_inputs())

    rejection = json.loads((tmp_path / "badindiceshash" / "partition_rejection.json").read_text())
    assert rejection["code"] == "invalid_partition_arg_indices"
    assert rejection["partition_arg_indices"] == ["abc"]


def test_partition_malformed_axis_emits_rejection_artifact(monkeypatch, tmp_path):
    from triton.backends.ascend import cpu_driver as ascend_cpu_driver

    signature_items = [
        ("Other", "*fp16"),
        ("nheads", "i32"),
    ]
    packed_metadata = _make_partition_test_metadata(
        tmp_path,
        hash_value="badaxishash",
        arg_names=[],
        axis="bad",
        arg_indices_json=json.dumps([0]),
    )

    monkeypatch.setattr(ascend_cpu_driver, "_materialize_prebuilt_elf", lambda *_: "/tmp/fake.elf")
    monkeypatch.setattr(ascend_cpu_driver, "_launch_single_riscv_partition", lambda *args, **kwargs: None)

    launcher = ascend_cpu_driver.make_riscv_qemu_launcher(signature_items, "_fwd_kernel")
    with pytest.raises(RuntimeError, match="qemu_partition_axis"):
        launcher(1, 2, 1, None, b"elf", packed_metadata, None, None, None, torch.zeros((1, 8, 2, 16)), 2)

    rejection = json.loads((tmp_path / "badaxishash" / "partition_rejection.json").read_text())
    assert rejection["code"] == "invalid_partition_axis_metadata"
    assert rejection["partition_axis"] is None
    assert rejection["partition_axis_raw"] == "bad"


def test_partition_non_integral_dependency_emits_rejection_artifact(monkeypatch, tmp_path):
    from triton.backends.ascend import cpu_driver as ascend_cpu_driver

    signature_items = [
        ("Q", "*fp16"),
        ("K", "*fp16"),
        ("V", "*fp16"),
        ("Out", "*fp16"),
        ("Lse", "*fp32"),
        ("TMP", "*fp32"),
        ("nheads", "i32"),
    ]
    packed_metadata = _make_partition_test_metadata(
        tmp_path,
        hash_value="floatdephash",
        dependencies=[[0.5, 1]],
    )

    monkeypatch.setattr(ascend_cpu_driver, "_materialize_prebuilt_elf", lambda *_: "/tmp/fake.elf")
    monkeypatch.setattr(ascend_cpu_driver, "_launch_single_riscv_partition", lambda *args, **kwargs: None)

    launcher = ascend_cpu_driver.make_riscv_qemu_launcher(signature_items, "_fwd_kernel")
    with pytest.raises(RuntimeError, match="non-negative JSON integer"):
        launcher(1, 2, 1, None, b"elf", packed_metadata, None, None, None, *_make_partition_test_inputs())

    rejection = json.loads((tmp_path / "floatdephash" / "partition_rejection.json").read_text())
    assert rejection["code"] == "invalid_partition_dependency_record"
    assert rejection["details"]["field"] == "producer_partition"


def test_partition_non_integral_linkage_emits_rejection_artifact(monkeypatch, tmp_path):
    from triton.backends.ascend import cpu_driver as ascend_cpu_driver

    signature_items = [
        ("Q", "*fp16"),
        ("K", "*fp16"),
        ("V", "*fp16"),
        ("Out", "*fp16"),
        ("Lse", "*fp32"),
        ("TMP", "*fp32"),
        ("nheads", "i32"),
    ]
    packed_metadata = _make_partition_test_metadata(
        tmp_path,
        hash_value="floatlinkhash",
        dependencies=[[0, 1]],
        linkages=[
            {
                "producer_partition": 0,
                "consumer_partition": 1,
                "producer_arg_index": 0.75,
                "consumer_arg_index": 0,
            }
        ],
    )

    monkeypatch.setattr(ascend_cpu_driver, "_materialize_prebuilt_elf", lambda *_: "/tmp/fake.elf")
    monkeypatch.setattr(ascend_cpu_driver, "_launch_single_riscv_partition", lambda *args, **kwargs: None)

    launcher = ascend_cpu_driver.make_riscv_qemu_launcher(signature_items, "_fwd_kernel")
    with pytest.raises(RuntimeError, match="non-negative JSON integer"):
        launcher(1, 2, 1, None, b"elf", packed_metadata, None, None, None, *_make_partition_test_inputs())

    rejection = json.loads((tmp_path / "floatlinkhash" / "partition_rejection.json").read_text())
    assert rejection["code"] == "invalid_partition_linkage_record"
    assert rejection["details"]["field"] == "producer_arg_index"


def test_llvm_path_falls_back_to_standalone_install(monkeypatch, tmp_path):
    from triton.backends.ascend import utils as ascend_utils

    workspace_root = tmp_path / "workspace"
    clang_tool = workspace_root / "install" / "llvm20-standalone" / "bin" / "clang"
    clang_tool.parent.mkdir(parents=True)
    clang_tool.write_text("")
    clang_tool.chmod(0o755)

    fake_utils = workspace_root / "triton-ascend" / "third_party" / "ascend" / "backend" / "utils.py"
    fake_utils.parent.mkdir(parents=True)
    fake_utils.write_text("# test")

    monkeypatch.setattr(ascend_utils, "__file__", str(fake_utils))
    monkeypatch.delenv("LLVM_ROOT", raising=False)

    assert ascend_utils._get_llvm_path("bin", "clang") == str(clang_tool)


def _write_fake_executable(path: Path, contents: str = "#!/bin/sh\nexit 0\n"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents)
    path.chmod(0o755)


def _write_fake_llc(path: Path, version_output: str):
    _write_fake_executable(
        path,
        "#!/bin/sh\n"
        "if [ \"$1\" = \"--version\" ]; then\n"
        "cat <<'EOF'\n"
        f"{version_output}\n"
        "EOF\n"
        "fi\n",
    )


def test_llvm_path_prefers_pinned_riscv_capable_toolchain(monkeypatch, tmp_path):
    from triton.backends.ascend import utils as ascend_utils

    workspace_root = tmp_path / "workspace"
    pinned_root = workspace_root / "install" / "llvm20-bishengir" / "bin"
    standalone_root = workspace_root / "install" / "llvm20-standalone" / "bin"
    pinned_clang = pinned_root / "clang"
    standalone_clang = standalone_root / "clang"
    _write_fake_llc(
        pinned_root / "llc",
        "Registered Targets:\n  riscv64 - 64-bit RISC-V\n  x86-64 - 64-bit X86\n",
    )
    _write_fake_executable(pinned_clang)
    _write_fake_llc(
        standalone_root / "llc",
        "Registered Targets:\n  riscv64 - 64-bit RISC-V\n  x86-64 - 64-bit X86\n",
    )
    _write_fake_executable(standalone_clang)

    fake_utils = workspace_root / "triton-ascend" / "third_party" / "ascend" / "backend" / "utils.py"
    fake_utils.parent.mkdir(parents=True)
    fake_utils.write_text("# test")

    monkeypatch.setattr(ascend_utils, "__file__", str(fake_utils))
    monkeypatch.delenv("LLVM_ROOT", raising=False)
    monkeypatch.setenv("TRITON_CPU_BACKEND_ARCH", "riscv64-qemu")

    assert ascend_utils._get_llvm_path("bin", "clang") == str(pinned_clang)


def test_llvm_path_prefers_riscv_capable_standalone_toolchain(monkeypatch, tmp_path):
    from triton.backends.ascend import utils as ascend_utils

    workspace_root = tmp_path / "workspace"
    pinned_root = workspace_root / "install" / "llvm20-bishengir" / "bin"
    standalone_root = workspace_root / "install" / "llvm20-standalone" / "bin"
    pinned_clang = pinned_root / "clang"
    standalone_clang = standalone_root / "clang"
    _write_fake_llc(
        pinned_root / "llc",
        "Registered Targets:\n  x86-64 - 64-bit X86\n",
    )
    _write_fake_executable(pinned_clang)
    _write_fake_llc(
        standalone_root / "llc",
        "Registered Targets:\n  riscv64 - 64-bit RISC-V\n  x86-64 - 64-bit X86\n",
    )
    _write_fake_executable(standalone_clang)

    fake_utils = workspace_root / "triton-ascend" / "third_party" / "ascend" / "backend" / "utils.py"
    fake_utils.parent.mkdir(parents=True)
    fake_utils.write_text("# test")

    monkeypatch.setattr(ascend_utils, "__file__", str(fake_utils))
    monkeypatch.delenv("LLVM_ROOT", raising=False)
    monkeypatch.setenv("TRITON_CPU_BACKEND_ARCH", "riscv64-qemu")

    assert ascend_utils._get_llvm_path("bin", "clang") == str(standalone_clang)


def test_llvm_path_override_requires_explicit_opt_in(monkeypatch, tmp_path):
    from triton.backends.ascend import utils as ascend_utils

    workspace_root = tmp_path / "workspace"
    pinned_tool = workspace_root / "install" / "llvm20-standalone" / "bin" / "clang"
    override_root = tmp_path / "override"
    override_tool = override_root / "bin" / "clang"
    pinned_tool.parent.mkdir(parents=True)
    override_tool.parent.mkdir(parents=True)
    pinned_tool.write_text("")
    override_tool.write_text("")
    pinned_tool.chmod(0o755)
    override_tool.chmod(0o755)

    fake_utils = workspace_root / "triton-ascend" / "third_party" / "ascend" / "backend" / "utils.py"
    fake_utils.parent.mkdir(parents=True)
    fake_utils.write_text("# test")

    monkeypatch.setattr(ascend_utils, "__file__", str(fake_utils))
    monkeypatch.setenv("LLVM_ROOT", str(override_root))
    monkeypatch.delenv("TRITON_ALLOW_LLVM_BASELINE_OVERRIDE", raising=False)

    assert ascend_utils._get_llvm_path("bin", "clang") == str(pinned_tool)

    monkeypatch.setenv("TRITON_ALLOW_LLVM_BASELINE_OVERRIDE", "1")

    assert ascend_utils._get_llvm_path("bin", "clang") == str(override_tool)


def test_riscv_guest_helper_sources_gate_on_zfh():
    from triton.backends.ascend import cpu_driver as ascend_cpu_driver

    no_zfh = {"target_features": "+m,+a,+f,+d,+c,+v,+zvl512b"}
    helpers = ascend_cpu_driver._get_riscv_guest_helper_sources(no_zfh)
    assert [p.name for p in helpers] == [
        "riscv_guest_truncsfhf2_bits.c",
        "riscv_guest_fp16_wrappers.S",
    ]

    with_zfh = {"target_features": "+m,+a,+f,+d,+c,+v,+zfh,+zvl512b"}
    assert ascend_cpu_driver._get_riscv_guest_helper_sources(with_zfh) == []


def test_riscv_guest_fp16_wrappers_use_register_moves():
    from triton.backends.ascend import cpu_driver as ascend_cpu_driver

    no_zfh = {"target_features": "+m,+a,+f,+d,+c,+v,+zvl512b"}
    wrapper_src = ascend_cpu_driver._get_riscv_guest_helper_sources(no_zfh)[1].read_text()
    extend_section = wrapper_src.split("__extendhfsf2:\n", 1)[1].split(
        "\n    .size __extendhfsf2", 1
    )[0]

    assert "fmv.x.w a0, fa0" in wrapper_src
    assert "fmv.w.x fa0, a0" in wrapper_src
    assert "fsw fa0" not in wrapper_src
    assert "flw fa0" not in wrapper_src
    assert ".globl __triton_riscv_extendhfsf2_bits" in wrapper_src
    assert "lla t1, traceExpectNextHeadPostBypassExtend" in wrapper_src
    assert ".extern traceEnableNextHeadStoreBypass" in wrapper_src
    assert ".extern traceNextHeadStoreBypassIndex" in wrapper_src
    assert ".extern traceNextHeadPostBypassResumeRa" in wrapper_src
    assert ".extern __triton_trace_next_head_store_rewrite_pre" in wrapper_src
    assert ".extern __triton_trace_next_head_store_rewrite_post" in wrapper_src
    assert "call __triton_maybe_bypass_next_head_extend_store" not in wrapper_src
    assert "bge t2, t4, .Lextendhfsf2_disable_bypass" in wrapper_src
    assert "sw a0, 0(t3)" in wrapper_src
    assert "addi t3, ra, 4" in wrapper_src
    assert "addi t6, s0, -0x500" in wrapper_src
    assert "call __triton_trace_next_head_store_rewrite_pre" in wrapper_src
    assert "call __triton_trace_next_head_store_rewrite_post" in wrapper_src
    assert "beq s4, sp, .Lextendhfsf2_trace_post_s4" in wrapper_src
    assert "beq s9, sp, .Lextendhfsf2_trace_post_s9" in wrapper_src
    assert "mv s4, t6" in wrapper_src
    assert "mv s9, t6" in wrapper_src
    assert "mv sp, t6" in wrapper_src
    assert "call __triton_riscv_extendhfsf2_bits" not in wrapper_src
    assert "call __triton_trace_next_head_extendhfsf2" not in wrapper_src
    assert "call __triton_trace_next_head_post_bypass_extendhfsf2" not in wrapper_src
    assert "sw t0, -0xb4(s0)" not in extend_section
    assert "sw t0, -0xac(s0)" not in extend_section
    assert "sw t0, -0xa4(s0)" not in extend_section
    assert "addi t3, t3, 0x24" not in extend_section
    assert "addi t3, t3, 0xcc" not in wrapper_src


def test_no_zfh_guest_runner_uses_external_fp16_helpers():
    from triton.backends.ascend import cpu_driver as ascend_cpu_driver

    packed_metadata = {
        "target_features": "+m,+a,+f,+d,+c,+v,+zvl512b",
        "qemu_explicit_abi_args": [
            {"kind": "visible_memref", "arg_index": 0, "name": "q"},
            {"kind": "launch", "type": "u32"},
            {"kind": "launch", "type": "u32"},
            {"kind": "launch", "type": "u32"},
        ],
        "qemu_total_memref_args": 1,
        "qemu_hidden_memref_args": 0,
        "qemu_pointer_arg_order": [0],
        "qemu_visible_tensor_args": 1,
        "qemu_scalar_args": 0,
        "qemu_trailing_launch_args": 3,
        "qemu_launch_arg_layout": "explicit_hivm_grid_only",
        "qemu_launcher_version": "explicit-hivm-abi-v17",
    }

    src = ascend_cpu_driver._generate_riscv_guest_src(
        [("arg0", "*fp16")], "_fwd_kernel", packed_metadata
    )

    assert "__extendhfsf2_bits_entry" not in src
    assert "__truncsfhf2_bits_entry" not in src
    assert '".globl __extendhfsf2\\n"' not in src
    assert '".globl __truncsfhf2\\n"' not in src
    assert "ulong traceNextHeadPostBypassResumeRa = 0;" in src
    assert "void __triton_trace_next_head_store_rewrite_pre(" in src
    assert "void __triton_trace_next_head_store_rewrite_post(" in src


def test_ttadapter_guest_trace_generation_keeps_stride_repair_placeholder(monkeypatch):
    from triton.backends.ascend import cpu_driver as ascend_cpu_driver

    monkeypatch.setenv("TRITON_QEMU_GUEST_TRACE", "1")

    packed_metadata = {
        "target_features": "+m,+a,+f,+d,+c,+v,+zvl128b",
        "qemu_total_memref_args": 1,
        "qemu_hidden_memref_args": 0,
        "qemu_pointer_arg_order": [0],
        "qemu_trailing_launch_args": 6,
        "qemu_launch_arg_layout": "program_num_program_id",
    }

    src = ascend_cpu_driver._generate_riscv_guest_src(
        [("arg0", "*fp16")], "_fwd_kernel", packed_metadata
    )

    assert "void memrefCopy" in src
    assert 'trace_literal("TRACE memrefCopy rank=");' in src
    assert "effectiveDstStrides = repairedDstStrides;" in src


def test_explicit_guest_memref_copy_trace_reads_live_regs_and_rewrites_repaired_strides(monkeypatch):
    from triton.backends.ascend import cpu_driver as ascend_cpu_driver

    monkeypatch.setenv("TRITON_QEMU_GUEST_TRACE", "1")

    packed_metadata = {
        "target_features": "+m,+a,+f,+d,+c,+v,+zvl512b",
        "qemu_explicit_abi_args": [
            {"kind": "visible_memref", "arg_index": 0, "name": "q"},
            {"kind": "launch", "type": "u32"},
            {"kind": "launch", "type": "u32"},
            {"kind": "launch", "type": "u32"},
        ],
        "qemu_total_memref_args": 1,
        "qemu_hidden_memref_args": 0,
        "qemu_pointer_arg_order": [0],
        "qemu_visible_tensor_args": 1,
        "qemu_scalar_args": 0,
        "qemu_trailing_launch_args": 3,
        "qemu_launch_arg_layout": "explicit_hivm_grid_only",
        "qemu_launcher_version": "explicit-hivm-abi-v17",
    }

    src = ascend_cpu_driver._generate_riscv_guest_src(
        [("arg0", "*fp16")], "_fwd_kernel", packed_metadata
    )

    assert 'asm volatile("mv %0, ra" : "=r"(memrefCallerRa));' in src
    assert 'asm volatile("mv %0, sp" : "=r"(memrefCallerSp));' in src
    assert 'asm volatile("mv %0, s0" : "=r"(memrefCallerFp));' in src
    assert "dstStrides[axis] = repairedDstStrides[axis];" in src
    assert 'trace_qword_window("TRACE dealloc-pre ptrs", (const ulong *)liveS4, 4);' in src
    assert 'trace_byte_window("TRACE dealloc-post flags-out", (const unsigned char *)liveS1, 4);' in src
    assert 'traceExpectNextHeadExtend = 1;' in src
    assert 'traceExpectNextHeadPostBypassExtend = 1;' in src
    assert 'trace_literal("TRACE next-head-extend armed-by-malloc-ra=");' in src
    assert 'trace_literal("TRACE next-head-post-bypass-extend resume-ra=");' in src
    assert 'trace_literal("TRACE next-head-post-bypass out-buf base=");' in src
    assert 'trace_qword_window("TRACE next-head-extend frame", (const ulong *)(liveFp - 0x150), 16);' in src
    assert "traceTrackLaterNextHead = 1;" in src
    assert "traceEnableNextHeadStoreBypass = 1;" in src
    assert "traceNextHeadStoreBypassIndex = 0;" in src
    assert 'trace_literal(" src16=");' in src
    assert 'trace_literal(" dst16=");' in src
    assert "callerRa == 0x15daaul" in src
    assert 'trace_literal("TRACE next-head-direct-arm caller-ra=");' in src
    assert 'trace_qword_window("TRACE next-head-direct-arm frame", (const ulong *)(callerFrame - 0x150), 16);' in src
    assert "traceNextHeadPostBypassResumeRa = resumeRa;" in src
    assert "rewrittenLaterNextHeadRa = callerRa + 8ul;" in src
    assert "switch (idx) {" in src
    assert "case 0:" in src
    assert "slotOffset = -0xc0;" in src
    assert "slotOffset = -0xa4;" in src
    assert "resumeRa = callerRa + 4ul;" in src
    assert "resumeRa = callerRa + 0x28ul;" not in src
    assert "*(unsigned int *)((char *)liveFp - 0xb4) = (unsigned int)bits;" not in src
    assert "*(unsigned int *)((char *)liveFp - 0xac) = (unsigned int)bits;" not in src
    assert "*(unsigned int *)((char *)liveFp - 0xa4) = (unsigned int)bits;" not in src
    assert "resumeRa = callerRa + 0xccul;" not in src
    assert 'trace_literal("TRACE next-head-malloc-rewrite caller-ra=");' in src
    assert 'trace_literal("TRACE next-head-malloc-rewrite slots-pre -0x108=");' in src
    assert 'trace_literal("TRACE next-head-malloc-rewrite slots-post -0x108=");' in src
    assert 'trace_literal("TRACE next-head-store-rewrite-pre caller-ra=");' in src
    assert 'trace_literal("TRACE next-head-store-rewrite-post caller-ra=");' in src
    assert "ulong mapSize = size == 0 ? 1 : size;" in src


def test_kernel_in_thread(device):
    # Test calling in a new thread sets a valid device context
    buf = torch.zeros((38016 * 1024, ), dtype=torch.float32, device=device)

    @triton.jit
    def _kernel(P, BLOCK: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offset = pid * BLOCK + tl.arange(0, BLOCK)

        p = tl.load(P + offset)
        tl.store(P + offset, p)

    def call_triton():
        N = buf.numel()
        grid = lambda meta: (triton.cdiv(N, meta["BLOCK"]), )
        _kernel[grid](buf, BLOCK=1024)
        getattr(torch, device).synchronize()

    call_triton()
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(call_triton)
        future.result()
