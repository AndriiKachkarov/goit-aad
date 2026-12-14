import json
from unittest.mock import Mock

from langchain_core.messages import AIMessage

from agent import build_graph, run_query
from react_runtime import run_react_step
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


def test_max_steps_stops_before_another_agent_call() -> None:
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


class _AdvancingClock:
    def __init__(self) -> None:
        self.value = 0.0

    def __call__(self) -> float:
        return self.value


def test_timeout_records_timeout_status() -> None:
    clock = _AdvancingClock()

    class TimeoutAgent:
        def invoke(self, _messages: object) -> AIMessage:
            clock.value = 121.0
            return AIMessage(content="Запізніла відповідь.")

    finalizer = Mock()
    result = run_query(
        build_graph(TimeoutAgent(), finalizer, clock=clock),
        "Повільний запит",
        RunConfig(timeout_seconds=120.0),
        "GUARD-TIMEOUT",
        clock=clock,
    )

    assert result["status"] == "timeout_reached"
    assert result["stop_reason"] == "timeout_reached"
    finalizer.invoke.assert_not_called()
    runtime_events = [
        event for event in result["trajectory"] if event["node_name"] == "runtime"
    ]
    assert runtime_events[-1]["output"] == {
        "status": "timeout_reached",
        "stop_reason": "timeout_reached",
    }


def test_loop_detection_stops_third_identical_tool_call() -> None:
    agent = Mock()
    agent.invoke.side_effect = [
        AIMessage(content="", tool_calls=[_tool_call("loop-1")]),
        AIMessage(content="", tool_calls=[_tool_call("loop-2")]),
        AIMessage(content="", tool_calls=[_tool_call("loop-3")]),
    ]
    finalizer = Mock()

    result = run_query(
        build_graph(agent, finalizer),
        "Запит, який зациклює tool",
        RunConfig(),
        "GUARD-LOOP",
    )

    tool_events = [
        event for event in result["trajectory"] if event["node_name"] == "tools"
    ]
    assert result["status"] == "loop_detected"
    assert result["stop_reason"] == "loop_detected"
    assert agent.invoke.call_count == 3
    finalizer.invoke.assert_not_called()
    assert tool_events[-1]["status"] == "loop_detected"
    assert tool_events[-1]["stop_reason"] == "loop_detected"
    assert tool_events[-1]["output"] == []


class _FakeTool:
    def __init__(self, name: str, outputs: list[str]) -> None:
        self.name = name
        self._outputs = outputs
        self.calls: list[dict[str, object]] = []

    def invoke(self, arguments: dict[str, object]) -> str:
        self.calls.append(arguments)
        return self._outputs.pop(0)


def _runtime_call(
    name: str,
    call_id: str,
    *,
    value: str | None = None,
) -> dict[str, object]:
    return {
        "name": name,
        "args": {"value": value if value is not None else call_id},
        "id": call_id,
        "type": "tool_call",
    }


def test_react_step_executes_sequential_safe_tools_and_retains_outputs() -> None:
    first = _FakeTool("first_tool", ['{"status":"success","data":1}'])
    second = _FakeTool("second_tool", ['{"status":"success","data":2}'])
    model = Mock()
    model.invoke.side_effect = [
        AIMessage(
            content="",
            tool_calls=[
                _runtime_call("first_tool", "first"),
                _runtime_call("second_tool", "second"),
            ],
        ),
        AIMessage(content="Готово."),
    ]

    result = run_react_step(model, [], [first, second], RunConfig())

    assert result.status == "completed"
    assert [call["value"] for call in first.calls + second.calls] == [
        "first",
        "second",
    ]
    assert result.tools_used == ["first_tool", "second_tool"]
    assert result.tool_outputs == [
        '{"status":"success","data":1}',
        '{"status":"success","data":2}',
    ]
    assert model.invoke.call_count == 2
    assert result.step_count == 2


def test_react_step_returns_explicit_guard_statuses() -> None:
    looping_model = Mock()
    looping_model.invoke.side_effect = [
        AIMessage(
            content="",
            tool_calls=[_runtime_call("first_tool", "one", value="same")],
        ),
        AIMessage(
            content="",
            tool_calls=[_runtime_call("first_tool", "two", value="same")],
        ),
        AIMessage(
            content="",
            tool_calls=[_runtime_call("first_tool", "three", value="same")],
        ),
    ]
    tool = _FakeTool("first_tool", ["one", "two"])

    loop_result = run_react_step(
        looping_model,
        [],
        [tool],
        RunConfig(),
    )

    assert loop_result.status == "loop_detected"
    assert loop_result.stop_reason == "loop_detected"
    assert looping_model.invoke.call_count == 3
    assert tool.calls == [{"value": "same"}, {"value": "same"}]

    max_model = Mock()
    max_model.invoke.return_value = AIMessage(
        content="",
        tool_calls=[_runtime_call("first_tool", "max")],
    )
    calls_before_max_step = len(tool.calls)
    max_result = run_react_step(
        max_model,
        [],
        [tool],
        RunConfig(max_steps=1),
    )
    assert max_result.status == "max_steps_reached"
    assert max_result.stop_reason == "max_steps_reached"
    assert max_model.invoke.call_count == 1
    assert len(tool.calls) == calls_before_max_step

    timeout_clock = _AdvancingClock()
    timeout_model = Mock()

    def timeout_response(_messages: object) -> AIMessage:
        timeout_clock.value = 2.0
        return AIMessage(content="Готово.")

    timeout_model.invoke.side_effect = timeout_response
    timeout_result = run_react_step(
        timeout_model,
        [],
        [tool],
        RunConfig(timeout_seconds=1.0),
        clock=timeout_clock,
    )
    assert timeout_result.status == "timeout_reached"
    assert timeout_result.stop_reason == "timeout_reached"
    assert timeout_model.invoke.call_count == 1
    assert len(tool.calls) == calls_before_max_step


def test_react_step_returns_tool_error_and_never_executes_unknown_tool() -> None:
    known = _FakeTool("known_tool", ['{"status":"success"}'])
    model = Mock()
    model.invoke.return_value = AIMessage(
        content="",
        tool_calls=[_runtime_call("unknown_tool", "unknown")],
    )

    result = run_react_step(model, [], [known], RunConfig())

    assert result.status == "tool_error"
    assert result.stop_reason == "tool_error"
    assert known.calls == []
    assert result.tool_outputs
    error_output = json.loads(result.tool_outputs[0])
    assert error_output["status"] == "error"
    assert "невідомий tool: unknown_tool" in error_output["error"]


def test_react_step_pauses_before_risky_tool_and_retains_safe_output() -> None:
    safe = _FakeTool("first_tool", ['{"status":"success","data":1}'])
    risky = _FakeTool("transfer_to_savings", ['{"status":"success"}'])
    model = Mock()
    model.invoke.return_value = AIMessage(
        content="",
        tool_calls=[
            _runtime_call("first_tool", "safe"),
            _runtime_call("transfer_to_savings", "risky"),
        ],
    )

    result = run_react_step(
        model,
        [],
        [safe, risky],
        RunConfig(),
        risky_tools=frozenset({"transfer_to_savings"}),
    )

    assert result.status == "pending_risk"
    assert result.stop_reason == "pending_risk"
    assert result.pending_risk is not None
    assert result.pending_risk["name"] == "transfer_to_savings"
    assert safe.calls == [{"value": "safe"}]
    assert risky.calls == []
    assert result.tool_outputs == ['{"status":"success","data":1}']


def test_react_step_does_not_report_unreached_risk_after_safe_tool_error() -> None:
    class FailingTool(_FakeTool):
        def invoke(self, arguments: dict[str, object]) -> str:
            self.calls.append(arguments)
            raise RuntimeError("safe tool failed")

    safe = FailingTool("first_tool", [])
    risky = _FakeTool("transfer_to_savings", ['{"status":"success"}'])
    model = Mock()
    model.invoke.return_value = AIMessage(
        content="",
        tool_calls=[
            _runtime_call("first_tool", "safe"),
            _runtime_call("transfer_to_savings", "unreached"),
        ],
    )

    result = run_react_step(
        model,
        [],
        [safe, risky],
        RunConfig(),
        risky_tools=frozenset({"transfer_to_savings"}),
    )

    assert result.status == "tool_error"
    assert result.pending_risk is None
    assert safe.calls == [{"value": "safe"}]
    assert risky.calls == []
    assert result.tool_outputs
    assert "safe tool failed" in json.loads(result.tool_outputs[0])["error"]
