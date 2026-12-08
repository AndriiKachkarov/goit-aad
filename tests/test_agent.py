from unittest.mock import Mock

from langchain_core.messages import AIMessage

from agent import REACT_TOOLS, AgentAnswer, build_graph, run_query
from safety import RunConfig


def _tool_call(name: str = "query_transactions") -> dict[str, object]:
    return {
        "name": name,
        "args": {
            "start_date": "2026-10-01",
            "end_date": "2026-10-31",
            "category": "Продукти",
        },
        "id": "call-1",
        "type": "tool_call",
    }


def test_react_graph_runs_agent_tools_agent_formatter_cycle() -> None:
    agent = Mock()
    agent.invoke.side_effect = [
        AIMessage(content="", tool_calls=[_tool_call()]),
        AIMessage(content="Готово.", tool_calls=[]),
    ]
    finalizer = Mock()
    finalizer.invoke.return_value = AgentAnswer(
        answer="Витрачено 3800 грн.",
        confidence=1.0,
        sources=["query_transactions"],
    )

    result = run_query(
        build_graph(agent, finalizer),
        "Скільки витрачено на продукти?",
        RunConfig(),
        "REACT-CYCLE",
    )

    assert result["status"] == "completed"
    assert agent.invoke.call_count == 2
    assert result["tools_used"] == ["query_transactions"]
    assert any("status" in output for output in result["tool_outputs"])
    assert result["final_answer"]["answer"] == "Витрачено 3800 грн."
    assert [event["node_name"] for event in result["trajectory"]] == [
        "agent",
        "tools",
        "agent",
        "formatter",
        "runtime",
    ]


def test_react_registry_excludes_risky_transfer_tool() -> None:
    assert {tool.name for tool in REACT_TOOLS} == {
        "query_transactions",
        "summarize_spending",
        "compare_categories",
        "check_budget_status",
        "search_knowledge",
    }
    assert "transfer_to_savings" not in {tool.name for tool in REACT_TOOLS}


def test_unknown_tool_produces_explicit_tool_error() -> None:
    agent = Mock()
    agent.invoke.return_value = AIMessage(
        content="",
        tool_calls=[_tool_call("unknown_tool")],
    )
    finalizer = Mock()

    result = run_query(
        build_graph(agent, finalizer),
        "Виконай невідомий виклик",
        RunConfig(),
        "REACT-UNKNOWN-TOOL",
    )

    assert result["status"] == "tool_error"
    assert result["stop_reason"] == "tool_error"
    assert result["error"]
    finalizer.invoke.assert_not_called()


def test_invalid_tool_arguments_return_json_error_envelope() -> None:
    agent = Mock()
    agent.invoke.return_value = AIMessage(
        content="",
        tool_calls=[{
            **_tool_call(),
            "args": {
                "start_date": "2026-11-01",
                "end_date": "2026-10-01",
            },
        }],
    )
    finalizer = Mock()

    result = run_query(
        build_graph(agent, finalizer),
        "Виконай некоректний виклик",
        RunConfig(),
        "REACT-INVALID-ARGS",
    )

    assert result["status"] == "tool_error"
    assert result["tool_outputs"]
    assert '"status": "error"' in result["tool_outputs"][0]


def test_blocking_model_is_bounded_by_timeout() -> None:
    import time

    class BlockingAgent:
        def invoke(self, _messages: object) -> AIMessage:
            time.sleep(0.2)
            return AIMessage(content="Запізніла відповідь.")

    started = time.monotonic()
    result = run_query(
        build_graph(BlockingAgent(), Mock()),
        "Повільний запит",
        RunConfig(timeout_seconds=0.01),
        "REACT-BLOCKING-TIMEOUT",
    )

    assert time.monotonic() - started < 0.15
    assert result["status"] == "timeout_reached"
