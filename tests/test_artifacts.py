import json
from pathlib import Path

from logger import REQUIRED_EVENT_FIELDS


def test_submission_artifacts_have_required_shape() -> None:
    root = Path(__file__).parents[1]
    trajectory_path = root / "trajectory.json"
    results_path = root / "test_results.json"

    assert trajectory_path.is_file()
    assert results_path.is_file()

    trajectory = json.loads(trajectory_path.read_text(encoding="utf-8"))
    results = json.loads(results_path.read_text(encoding="utf-8"))
    runs = trajectory["runs"]
    events = [
        event
        for run in runs
        for event in run["trajectory"]
    ]

    assert runs
    assert events
    assert {"agent", "tools", "formatter", "runtime"} <= {
        event["node_name"] for event in events
    }
    assert all(
        set(REQUIRED_EVENT_FIELDS) <= event.keys()
        for event in events
    )
    assert results["summary"]["total"] == results["summary"]["passed"]

    for path in (trajectory_path, results_path):
        contents = path.read_text(encoding="utf-8").lower()
        assert "api_key=" not in contents
        assert '"api_key": "' not in contents
        assert "session_cookie=" not in contents
        assert "authorization: bearer " not in contents
