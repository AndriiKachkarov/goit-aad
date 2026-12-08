import json
from pathlib import Path

from logger import REQUIRED_EVENT_FIELDS
from run_live import run_react_demonstrations


def test_react_demo_writes_safe_submission_artifacts(tmp_path) -> None:
    trajectory_path = tmp_path / "trajectory.json"
    results_path = tmp_path / "test_results.json"

    runs = run_react_demonstrations(
        trajectory_path=trajectory_path,
        results_path=results_path,
    )

    trajectory = json.loads(trajectory_path.read_text(encoding="utf-8"))
    results = json.loads(results_path.read_text(encoding="utf-8"))

    assert len(runs) >= 6
    assert trajectory["runs"]
    assert results["runs"]
    assert {run["status"] for run in runs} >= {
        "completed",
        "max_steps_reached",
        "timeout_reached",
        "loop_detected",
    }
    for run in trajectory["runs"]:
        assert {
            "test_id",
            "status",
            "stop_reason",
            "step_count",
            "tools_used",
            "elapsed_ms",
            "trajectory",
        } <= run.keys()
        for event in run["trajectory"]:
            assert set(REQUIRED_EVENT_FIELDS) <= event.keys()
            assert "GEMINI_API_KEY" not in json.dumps(event)


def test_verbose_test_report_is_safe_submission_artifact() -> None:
    report = Path("pytest_results.txt").read_text(encoding="utf-8")

    assert "pytest -v" in report
    assert "passed" in report
    assert "GEMINI_API_KEY" not in report
