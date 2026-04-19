import os
import subprocess
import sys
from pathlib import Path


def _repo_root():
    for path in Path(__file__).resolve().parents:
        if (path / "scripts").is_dir() and (path / "triton-ascend").is_dir():
            return path
    raise RuntimeError("could not find ascend-riscv repo root")


def maybe_run_riscv_qemu_acceptance(script_name: str, default_args: list[str]):
    if "--cuda-tutorial" in sys.argv:
        sys.argv.remove("--cuda-tutorial")
        return
    if os.environ.get("TRITON_TUTORIAL_BACKEND", "riscv64-qemu") not in {
        "riscv64-qemu",
        "qemu",
        "riscv",
    }:
        return

    root = _repo_root()
    cmd = [sys.executable, str(root / "scripts" / script_name), *default_args, *sys.argv[1:]]
    print("Running RISC-V/QEMU tutorial smoke:", flush=True)
    print(" ".join(cmd), flush=True)
    raise SystemExit(subprocess.run(cmd, cwd=root).returncode)
