import importlib.util
from pathlib import Path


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

    assert summary["expected_cases"] == 2
    assert summary["completed_cases"] == 1
    assert summary["pass"] is False
    assert (tmp_path / "summary.json").exists()


def test_build_case_error_result_marks_failure(tmp_path):
    result = MODULE.build_case_error_result(tmp_path / "causal", True, 1e-2, 20.0, RuntimeError("boom"))

    assert result["pass"] is False
    assert result["completed"] is False
    assert "RuntimeError: boom" == result["error"]
