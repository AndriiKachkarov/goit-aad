import json
from pathlib import Path
from unittest.mock import Mock

from langchain_core.messages import AIMessage

from agent import AgentAnswer, build_graph, run_query
from logger import REQUIRED_EVENT_FIELDS, write_trajectory
from run_live import _guard_demonstration_runs
from safety import RunConfig


def _tool_call(call_id: str = "guard-call-1") -> dict[str, object]:
    return {
        "name": "query_transactions",
        "args": {
            "start_date": "2026-10-01",
            "end_date": "2026-10-31",
            "category": "Продукти",
        },
        "id": call_id,
        "type": "tool_call",
    }


def _completed_run() -> dict[str, object]:
    agent = Mock()
    agent.invoke.side_effect = [
        AIMessage(content="", tool_calls=[_tool_call()]),
        AIMessage(content="Готово.", tool_calls=[]),
    ]
    finalizer = Mock()
    finalizer.invoke.return_value = AgentAnswer(
        answer="Готово.",
        confidence=1.0,
        sources=["query_transactions"],
    )

    return run_query(
        build_graph(agent, finalizer),
        "Скільки витрачено на Продукти?",
        RunConfig(),
        "GUARD-COMPLETED",
    )


def test_max_steps_runtime_guard_stops_before_tool_execution() -> None:
    agent = Mock()
    agent.invoke.return_value = AIMessage(
        content="",
        tool_calls=[_tool_call()],
    )
    finalizer = Mock()

    result = run_query(
        build_graph(agent, finalizer),
        "Запит, який потребує tool",
        RunConfig(max_steps=1),
        "GUARD-MAX-STEPS",
    )

    assert result["status"] == "max_steps_reached"
    assert result["stop_reason"] == "max_steps_reached"
    assert agent.invoke.call_count == 1
    finalizer.invoke.assert_not_called()
    assert [event["node_name"] for event in result["trajectory"]] == [
        "agent",
        "formatter",
        "runtime",
    ]


class _AdvancingClock:
    def __init__(self) -> None:
        self.value = 0.0

    def __call__(self) -> float:
        return self.value


class _TimeoutAgent:
    def __init__(self, clock: _AdvancingClock) -> None:
        self.clock = clock

    def invoke(self, messages: object) -> AIMessage:
        del messages
        self.clock.value = 0.05
        return AIMessage(content="Запізніла відповідь.", tool_calls=[])


def _timeout_run(test_id: str) -> dict[str, object]:
    clock = _AdvancingClock()
    return run_query(
        build_graph(
            _TimeoutAgent(clock),
            Mock(),
            clock=clock,
        ),
        "Повільний запит",
        RunConfig(timeout_seconds=0.01),
        test_id,
        clock=clock,
    )


def test_timeout_runtime_guard_records_runtime_event() -> None:
    finalizer = Mock()
    clock = _AdvancingClock()
    agent = _TimeoutAgent(clock)

    result = run_query(
        build_graph(agent, finalizer, clock=clock),
        "Повільний запит",
        RunConfig(timeout_seconds=0.01),
        "GUARD-TIMEOUT",
        clock=clock,
    )

    assert result["status"] == "timeout_reached"
    assert result["stop_reason"] == "timeout_reached"
    finalizer.invoke.assert_not_called()
    assert any(
        event["node_name"] == "runtime"
        for event in result["trajectory"]
    )


def test_loop_detection_stops_third_identical_tool_call() -> None:
    agent = Mock()
    agent.invoke.side_effect = [
        AIMessage(content="", tool_calls=[_tool_call("loop-call-1")]),
        AIMessage(content="", tool_calls=[_tool_call("loop-call-2")]),
        AIMessage(content="", tool_calls=[_tool_call("loop-call-3")]),
    ]
    finalizer = Mock()

    result = run_query(
        build_graph(agent, finalizer),
        "Запит, який зациклює tool",
        RunConfig(),
        "GUARD-LOOP",
    )

    tool_events = [
        event
        for event in result["trajectory"]
        if event["node_name"] == "tools"
    ]
    assert result["status"] == "loop_detected"
    assert result["stop_reason"] == "loop_detected"
    assert agent.invoke.call_count == 3
    finalizer.invoke.assert_not_called()
    assert len(tool_events) == 3
    assert len(tool_events[0]["output"]) == 1
    assert len(tool_events[1]["output"]) == 1
    assert len(tool_events[2]["output"]) == 0
    assert tool_events[2]["stop_reason"] == "loop_detected"


def test_trajectory_json_contains_all_runtime_event_types(tmp_path: Path) -> None:
    timeout_result = _timeout_run("JSON-TIMEOUT")
    path = tmp_path / "trajectory.json"

    write_trajectory([_completed_run(), timeout_result], path)

    payload = json.loads(path.read_text(encoding="utf-8"))
    events = [
        event
        for run in payload["runs"]
        for event in run["trajectory"]
    ]
    node_names = {event["node_name"] for event in events}

    assert events
    assert {"agent", "tools", "formatter", "runtime"} <= node_names
    assert all(
        set(REQUIRED_EVENT_FIELDS) <= event.keys()
        for event in events
    )


def test_guard_demonstrations_cover_all_triggered_statuses() -> None:
    runs = _guard_demonstration_runs()

    assert [run["test_id"] for run in runs] == [
        "GUARD-MAX-STEPS",
        "GUARD-TIMEOUT",
        "GUARD-LOOP",
    ]
    assert [run["status"] for run in runs] == [
        "max_steps_reached",
        "timeout_reached",
        "loop_detected",
    ]
