from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NotRequired, TypedDict

from safety import RunStatus


class TrajectoryEvent(TypedDict):
    step_number: int
    node_name: str
    input: Any
    output: Any
    tool_calls: list[dict[str, Any]]
    timestamp: str
    duration_ms: float
    status: RunStatus
    stop_reason: str | None
    agent_name: NotRequired[str]


REQUIRED_EVENT_FIELDS = (
    "step_number",
    "node_name",
    "input",
    "output",
    "tool_calls",
    "timestamp",
    "duration_ms",
    "status",
    "stop_reason",
)
_REDACTED = "[REDACTED]"
_SECRET_KEY_MARKERS = (
    "api_key",
    "authorization",
    "cookie",
    "password",
    "secret",
    "token",
)


def make_trajectory_event(
    *,
    step_number: int,
    node_name: str,
    tool_names: Sequence[str],
    tool_calls: Sequence[Mapping[str, Any]] | None = None,
    input_data: Any | None = None,
    output_data: Any | None = None,
    input_kind: str | None = None,
    input_count: int = 0,
    output_kind: str | None = None,
    output_count: int = 0,
    timestamp: str | None = None,
    duration_ms: float,
    status: RunStatus,
    stop_reason: str | None,
    agent_name: str | None = None,
) -> TrajectoryEvent:
    if input_data is None:
        input_data = {"kind": input_kind or "unknown", "count": input_count}
    if output_data is None:
        output_data = {"kind": output_kind or "unknown", "count": output_count}
    event: TrajectoryEvent = {
        "step_number": step_number,
        "node_name": node_name,
        "input": input_data,
        "output": output_data,
        "tool_calls": (
            _json_safe(list(tool_calls))
            if tool_calls is not None
            else [{"name": name} for name in tool_names]
        ),
        "timestamp": timestamp or datetime.now(timezone.utc).isoformat(),
        "duration_ms": round(duration_ms, 3),
        "status": status,
        "stop_reason": stop_reason,
    }
    if agent_name is not None:
        event["agent_name"] = agent_name
    return event


def annotate_tool_transports(
    calls: Sequence[Mapping[str, Any]],
    tools_by_name: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Include explicit transport metadata for tools that define it."""
    annotated: list[dict[str, Any]] = []
    for call in calls:
        tool = tools_by_name.get(str(call.get("name", "")))
        metadata = (getattr(tool, "metadata", None) or {}) if tool is not None else {}
        transport = metadata.get("transport")
        annotated.append(
            {**call, "transport": transport} if transport is not None else dict(call)
        )
    return annotated


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        safe: dict[str, Any] = {}
        for key, item in value.items():
            key_text = str(key).lower()
            safe[key_text] = (
                _REDACTED
                if any(marker in key_text for marker in _SECRET_KEY_MARKERS)
                else _json_safe(item)
            )
        return safe
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_json_safe(item) for item in value]
    return str(value)


def _safe_trajectory_event(event: Mapping[str, Any]) -> dict[str, Any]:
    tool_calls = event.get("tool_calls", [])
    safe_tool_calls = [
        _json_safe(call)
        for call in tool_calls
        if isinstance(call, Mapping) and "name" in call
    ]
    safe_event = {
        "step_number": event["step_number"],
        "node_name": event["node_name"],
        "input": _json_safe(event.get("input")),
        "output": _json_safe(event.get("output")),
        "tool_calls": safe_tool_calls,
        "timestamp": event["timestamp"],
        "duration_ms": event["duration_ms"],
        "status": event["status"],
        "stop_reason": event["stop_reason"],
    }
    if "agent_name" in event:
        safe_event["agent_name"] = str(event["agent_name"])
    return safe_event


def _safe_trajectory_run(run: Mapping[str, Any]) -> dict[str, Any]:
    safe_run = {
        field: run[field]
        for field in (
            "test_id",
            "status",
            "stop_reason",
            "step_count",
            "tools_used",
            "elapsed_ms",
        )
        if field in run
    }
    if "tools_used" in safe_run:
        safe_run["tools_used"] = [str(name) for name in safe_run["tools_used"]]
    if "trajectory" in run:
        safe_run["trajectory"] = [
            _safe_trajectory_event(event) for event in run["trajectory"]
        ]
    return safe_run


def _safe_test_report(report: Mapping[str, Any]) -> dict[str, Any]:
    safe_report = {
        field: report[field]
        for field in ("test_id", "complexity", "query", "passed", "limits")
        if field in report
    }
    if report.get("error") is not None:
        safe_report["error"] = str(report["error"])
    if "expected" in report:
        expected = report["expected"]
        safe_report["expected"] = {
            field: expected[field]
            for field in (
                "status",
                "required_tool",
                "required_tools",
                "answer_fragments",
            )
            if field in expected
        }
    if "actual" in report:
        actual = report["actual"]
        safe_report["actual"] = {
            field: actual[field]
            for field in (
                "status",
                "stop_reason",
                "answer",
                "confidence",
                "sources",
                "step_count",
                "tools_used",
                "elapsed_ms",
            )
            if field in actual
        }
    return safe_report


def write_trajectory(runs: list[dict[str, Any]], path: Path) -> None:
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runs": [_safe_trajectory_run(run) for run in runs],
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def write_test_results(results: dict[str, Any], path: Path) -> None:
    safe_results = {
        field: results[field]
        for field in ("generated_at", "provider", "model", "summary")
        if field in results
    }
    if "runs" in results:
        safe_results["runs"] = [
            _safe_test_report(run) for run in results["runs"]
        ]
    path.write_text(
        json.dumps(safe_results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
