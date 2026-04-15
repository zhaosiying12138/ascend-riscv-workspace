#!/usr/bin/env python3

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def parse_debug_command(command: list[str]) -> tuple[str, str, str, tuple[int, int, int] | None]:
    qemu_executable = command[0] if command else "qemu-riscv64"
    qemu_cpu = ""
    qemu_sysroot = ""
    grid = None
    idx = 1
    while idx < len(command):
        token = command[idx]
        if token == "-cpu" and idx + 1 < len(command):
            qemu_cpu = command[idx + 1]
            idx += 2
            continue
        if token == "-L" and idx + 1 < len(command):
            qemu_sysroot = command[idx + 1]
            idx += 2
            continue
        if token.startswith("-"):
            idx += 1
            continue
        if idx + 4 < len(command):
            grid = (int(command[idx + 2]), int(command[idx + 3]), int(command[idx + 4]))
        break
    return qemu_executable, qemu_cpu, qemu_sysroot, grid


def sorted_partition_args(artifact_dir: Path) -> list[Path]:
    args = list(artifact_dir.glob("partition0_qemu_partition0_arg*.bin"))
    if not args:
        raise SystemExit(f"missing partition arg buffers under {artifact_dir}")

    def key(path: Path) -> int:
        stem = path.stem
        return int(stem.rsplit("arg", 1)[1])

    return sorted(args, key=key)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replay a failed public-path QEMU artifact bundle with optional QEMU overrides."
    )
    parser.add_argument(
        "--artifact-dir",
        required=True,
        help="Leaf artifact directory that contains kernel.elf, metadata.json, and partition0_qemu_* debug files",
    )
    parser.add_argument(
        "--qemu-executable",
        default="",
        help="Override the QEMU executable used for replay",
    )
    parser.add_argument(
        "--qemu-cpu",
        default="",
        help="Override the QEMU CPU model/property string used for replay",
    )
    parser.add_argument(
        "--qemu-sysroot",
        default="",
        help="Override the QEMU -L sysroot used for replay",
    )
    parser.add_argument(
        "--grid",
        nargs=3,
        type=int,
        metavar=("GRID_X", "GRID_Y", "GRID_Z"),
        help="Override grid dimensions when partition0_qemu_command.json is absent or should be ignored",
    )
    parser.add_argument(
        "--extra-qemu-arg",
        action="append",
        default=[],
        help="Append an extra QEMU argument before the guest ELF path; may be repeated",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=20.0,
        help="Replay timeout in seconds",
    )
    args = parser.parse_args()

    artifact_dir = Path(args.artifact_dir).resolve()
    kernel_elf = artifact_dir / "kernel.elf"
    metadata_path = artifact_dir / "metadata.json"
    meta_bin = artifact_dir / "partition0_qemu_meta.bin"
    command_json = artifact_dir / "partition0_qemu_command.json"
    for path in (kernel_elf, metadata_path, meta_bin):
        if not path.is_file():
            raise SystemExit(f"missing required artifact file: {path}")

    metadata = json.loads(metadata_path.read_text())
    debug_command = json.loads(command_json.read_text()) if command_json.is_file() else []
    default_qemu_executable, default_qemu_cpu, default_qemu_sysroot, default_grid = parse_debug_command(
        debug_command
    )
    grid = tuple(args.grid) if args.grid else default_grid
    if grid is None:
        raise SystemExit("missing grid information; pass --grid GRID_X GRID_Y GRID_Z")

    qemu_executable = (
        args.qemu_executable
        or default_qemu_executable
        or metadata.get("qemu_executable", "")
        or "qemu-riscv64"
    )
    qemu_cpu = args.qemu_cpu or default_qemu_cpu or metadata.get("qemu_cpu", "")
    qemu_sysroot = args.qemu_sysroot or default_qemu_sysroot or metadata.get("qemu_sysroot", "")
    arg_files = sorted_partition_args(artifact_dir)

    with tempfile.TemporaryDirectory(prefix="qemu-artifact-replay-") as tmpdir:
        tmpdir = Path(tmpdir)
        replay_elf = tmpdir / "kernel.elf"
        replay_meta = tmpdir / "meta.bin"
        shutil.copy2(kernel_elf, replay_elf)
        shutil.copy2(meta_bin, replay_meta)
        replay_elf.chmod(replay_elf.stat().st_mode | 0o111)

        replay_args = []
        for src in arg_files:
            dst = tmpdir / src.name.replace("partition0_qemu_", "", 1)
            shutil.copy2(src, dst)
            replay_args.append(str(dst))

        cmd = [qemu_executable]
        if qemu_cpu:
            cmd += ["-cpu", qemu_cpu]
        if qemu_sysroot:
            cmd += ["-L", qemu_sysroot]
        cmd += args.extra_qemu_arg
        cmd += [str(replay_elf), str(replay_meta), *(str(v) for v in grid), *replay_args]

        print(json.dumps({"command": cmd}, indent=2))
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=args.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            if exc.stdout:
                sys.stdout.write(exc.stdout)
            if exc.stderr:
                sys.stderr.write(exc.stderr)
            raise SystemExit(124)

        if result.stdout:
            sys.stdout.write(result.stdout)
        if result.stderr:
            sys.stderr.write(result.stderr)
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
