import importlib.util
import json
from pathlib import Path
import sys

import pytest


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_flashattn_forward_acceptance.py"
SPEC = importlib.util.spec_from_file_location("run_flashattn_forward_acceptance", SCRIPT_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_result_passes_thresholds_checks_both_abs_and_rel():
    assert MODULE.result_passes_thresholds(0.001, 3.0, 1e-2, 20.0)
    assert not MODULE.result_passes_thresholds(0.02, 3.0, 1e-2, 20.0)
    assert not MODULE.result_passes_thresholds(0.001, 21.0, 1e-2, 20.0)


def test_build_validation_result_persists_thresholds_and_pass():
    result = MODULE.build_validation_result(
        Path("/tmp/noncausal"),
        causal=False,
        dtype="torch.float16",
        shape=[1, 2, 128, 64],
        max_abs_err=0.0009765625,
        max_rel_err=3.5,
        abs_tol=1e-2,
        rel_tol=20.0,
    )

    assert result["artifact_dir"] == "/tmp/noncausal"
    assert result["abs_threshold"] == 1e-2
    assert result["rel_threshold"] == 20.0
    assert result["pass"] is True
    assert result["completed"] is True


def test_configure_guest_trace_env_sets_and_clears(monkeypatch):
    monkeypatch.setenv("TRITON_QEMU_GUEST_TRACE", "stale")

    MODULE.configure_guest_trace_env(False)
    assert "TRITON_QEMU_GUEST_TRACE" not in MODULE.os.environ

    MODULE.configure_guest_trace_env(True)
    assert MODULE.os.environ["TRITON_QEMU_GUEST_TRACE"] == "1"


def test_write_summary_marks_incomplete_root_as_failure(tmp_path):
    results = [
        MODULE.build_validation_result(
            tmp_path / "noncausal",
            causal=False,
            dtype="torch.float16",
            shape=[1, 2, 128, 64],
            max_abs_err=0.001,
            max_rel_err=4.0,
            abs_tol=1e-2,
            rel_tol=20.0,
        )
    ]

    summary = MODULE.write_summary(tmp_path, results, 1e-2, 20.0)
    summary_text = (tmp_path / "summary.json").read_text()

    assert summary["expected_cases"] == 2
    assert summary["completed_cases"] == 1
    assert summary["completed"] is False
    assert summary["pass"] is False
    assert '"max_rel_err": "Infinity"' not in summary_text
    assert (tmp_path / "summary.json").exists()


def test_build_case_error_result_marks_failure(tmp_path):
    result = MODULE.build_case_error_result(tmp_path / "causal", True, 1e-2, 20.0, RuntimeError("boom"))

    assert result["pass"] is False
    assert result["completed"] is False
    assert result["max_abs_err"] is None
    assert result["max_rel_err"] is None
    assert "RuntimeError: boom" == result["error"]


def test_write_json_normalizes_non_finite_metrics(tmp_path):
    payload = {
        "max_abs_err": float("nan"),
        "max_rel_err": float("inf"),
        "nested": {"neg_inf": float("-inf")},
    }

    MODULE.write_json(tmp_path / "payload.json", payload)

    written = json.loads((tmp_path / "payload.json").read_text())
    assert written["max_abs_err"] == "NaN"
    assert written["max_rel_err"] == "Infinity"
    assert written["nested"]["neg_inf"] == "-Infinity"


def test_main_writes_case_local_failure_artifacts_and_strict_json_safe_summary(tmp_path, monkeypatch):
    artifact_dir = tmp_path / "artifacts"
    flash_root = tmp_path / "flash-attention"
    flash_root.mkdir()

    monkeypatch.setattr(MODULE.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(MODULE, "load_flash_attn_module", lambda root: object())

    def failing_run_case(mod, artifact_dir_arg, causal, abs_tol, rel_tol):
        raise RuntimeError(f"boom-{causal}")

    monkeypatch.setattr(MODULE, "run_case", failing_run_case)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_flashattn_forward_acceptance.py",
            "--flash-attn-root",
            str(flash_root),
            "--artifact-dir",
            str(artifact_dir),
        ],
    )
    monkeypatch.setenv("TRITON_QEMU_GUEST_TRACE", "stale")

    with pytest.raises(SystemExit) as excinfo:
        MODULE.main()

    assert excinfo.value.code == 1
    assert "TRITON_QEMU_GUEST_TRACE" not in MODULE.os.environ

    noncausal = json.loads((artifact_dir / "noncausal" / "validation.json").read_text())
    causal = json.loads((artifact_dir / "causal" / "validation.json").read_text())
    summary_text = (artifact_dir / "summary.json").read_text()
    summary = json.loads(summary_text)

    assert noncausal["completed"] is False
    assert noncausal["pass"] is False
    assert noncausal["error"] == "RuntimeError: boom-False"
    assert causal["error"] == "RuntimeError: boom-True"
    assert summary["completed"] is False
    assert summary["completed_cases"] == 0
    assert summary["pass"] is False
    assert "Infinity" not in summary_text
    assert "NaN" not in summary_text
