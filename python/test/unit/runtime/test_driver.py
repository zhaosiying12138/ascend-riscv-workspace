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
