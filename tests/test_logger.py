import json

from logger import (
    REQUIRED_EVENT_FIELDS,
    make_trajectory_event,
    write_test_results,
    write_trajectory,
)


def test_trajectory_event_contains_required_fields() -> None:
    event = make_trajectory_event(
        step_number=1,
        node_name="agent",
        input_kind="messages",
        input_count=1,
        output_kind="message",
        output_count=1,
        tool_names=[],
        timestamp="2026-11-24T00:00:00+00:00",
        duration_ms=12.5,
        status="running",
        stop_reason=None,
    )

    assert set(REQUIRED_EVENT_FIELDS) <= event.keys()
    assert event["step_number"] == 1
    assert event["node_name"] == "agent"
    assert event["input"] == {
        "kind": "messages",
        "count": 1,
    }
    assert event["duration_ms"] == 12.5


def test_write_trajectory_round_trips_json(tmp_path) -> None:
    path = tmp_path / "trajectory-output.json"
    runs = [{
        "test_id": "TC-001",
        "query": "safe query",
        "trajectory": [{
            "step_number": 1,
            "node_name": "agent",
            "input": {
                "messages": [{
                    "type": "human",
                    "content": "safe query",
                }],
            },
            "output": {
                "type": "ai",
                "content": "safe answer",
            },
            "tool_calls": [{
                "name": "query_transactions",
                "args": {"category": "Продукти"},
            }],
            "timestamp": "2026-11-24T00:00:00+00:00",
            "duration_ms": 1.0,
            "status": "running",
            "stop_reason": None,
        }],
    }]

    write_trajectory(runs, path)

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["runs"] == [{
        "test_id": "TC-001",
        "trajectory": [{
            "step_number": 1,
            "node_name": "agent",
            "input": {
                "messages": [{
                    "type": "human",
                    "content": "safe query",
                }],
            },
            "output": {
                "type": "ai",
                "content": "safe answer",
            },
            "tool_calls": [{
                "name": "query_transactions",
                "args": {"category": "Продукти"},
            }],
            "timestamp": "2026-11-24T00:00:00+00:00",
            "duration_ms": 1.0,
            "status": "running",
            "stop_reason": None,
        }],
    }]
    assert "safe query" in path.read_text(encoding="utf-8")
    assert "safe answer" in path.read_text(encoding="utf-8")
    assert "Продукти" in path.read_text(encoding="utf-8")
    assert "generated_at" in payload


def test_write_test_results_round_trips_safe_report(tmp_path) -> None:
    path = tmp_path / "results-output.json"
    results = {
        "runs": [
            {
                "test_id": "TC-001",
                "query": "safe test query",
                "error": "ValueError: invalid input",
                "status": "completed",
                "stop_reason": "completed",
                "actual": {
                    "answer": "safe test answer",
                    "status": "completed",
                },
            }
        ]
    }

    write_test_results(results, path)

    written = json.loads(path.read_text(encoding="utf-8"))
    assert written["runs"] == [{
        "test_id": "TC-001",
        "query": "safe test query",
        "error": "ValueError: invalid input",
        "actual": {
            "status": "completed",
            "answer": "safe test answer",
        },
    }]
