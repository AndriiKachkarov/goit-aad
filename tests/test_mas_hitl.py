import asyncio
import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool

from agent import AgentAnswer
from hitl import run_hitl_cycle
from mas_langgraph import MASModels, build_mas_graph
from mcp_client import load_finance_mcp_tools
from plan_execute import (
    Plan,
    ReplanDecision,
    get_sqlite_saver,
    make_risky_action_node,
)
from tools_legacy import TransferToSavingsInput

MCP_SERVER_PATH = Path(__file__).resolve().parents[1] / "mcp_server.py"


class BillingRouter:
    def invoke(self, _prompt: str) -> dict[str, str | None]:
        return {"action": "billing", "reasoning": "Потрібен план бюджету."}


class Chat:
    def bind_tools(self, _tools: list[object]) -> "Chat":
        return self

    def invoke(self, _messages: list[object]) -> AIMessage:
        return AIMessage(content="Відповідь.")


class Planner:
    def invoke(self, _prompt: str) -> Plan:
        return Plan(
            goal="Зробити заощадження",
            steps=["Переказати суму після схвалення", "Підсумувати результат"],
        )


class RiskExecutor:
    def bind_tools(self, _tools: list[object]) -> "RiskExecutor":
        return self

    def invoke(self, messages: list[object]) -> AIMessage:
        if any(isinstance(message, ToolMessage) for message in messages):
            return AIMessage(content="Результат дії оброблено.")
        return AIMessage(
            content="Потрібне схвалення переказу.",
            tool_calls=[
                {
                    "name": "transfer_to_savings",
                    "args": {
                        "amount": 250.0,
                        "destination_account": "Резерв",
                        "reason": "Поповнення заощаджень",
                    },
                    "id": "mas-hitl-transfer",
                    "type": "tool_call",
                }
            ],
        )


class Replanner:
    def invoke(self, _prompt: str) -> ReplanDecision:
        return ReplanDecision(action="finish", reasoning="Достатньо даних.")


class Formatter:
    def invoke(self, _payload: object) -> AgentAnswer:
        return AgentAnswer(answer="Завершено.", confidence=1.0, sources=[])


def _models() -> MASModels:
    return MASModels(
        router=BillingRouter(),
        handoff_router=BillingRouter(),
        chat=Chat(),
        formatter=Formatter(),
        planner=Planner(),
        executor=RiskExecutor(),
        replanner=Replanner(),
    )


def _transfer_tool(calls: list[dict[str, object]]) -> StructuredTool:
    def transfer(
        amount: float,
        destination_account: str,
        reason: str,
    ) -> str:
        calls.append(
            {
                "amount": amount,
                "destination_account": destination_account,
                "reason": reason,
            }
        )
        return json.dumps(
            {"status": "success", "data": {"simulated": True, "amount": amount}}
        )

    return StructuredTool.from_function(
        func=transfer,
        name="transfer_to_savings",
        description="Simulated savings transfer.",
        args_schema=TransferToSavingsInput,
    )


def _graph(db_path, tool, *, agent_name: str = "billing"):
    saver = get_sqlite_saver(str(db_path))
    graph = build_mas_graph(
        _models(),
        tools={agent_name: [tool]},
        checkpointer=saver,
    )
    return graph, saver


def test_restart_then_approve_executes_once(tmp_path) -> None:
    db_path = tmp_path / "mas-hitl.db"
    calls: list[dict[str, object]] = []
    config = {"configurable": {"thread_id": "mas-hitl-approve"}}
    graph_before, saver_before = _graph(db_path, _transfer_tool(calls))

    graph_before.invoke(
        {"messages": [HumanMessage(content="Зроби переказ до резерву")]},
        config=config,
    )
    assert calls == []
    saver_before.conn.close()

    graph_after, saver_after = _graph(db_path, _transfer_tool(calls))
    interrupt_payload: dict[str, object] = {}

    def approve(payload: dict[str, object]) -> dict[str, object]:
        interrupt_payload.update(payload)
        return {"decision": "approve"}

    result = run_hitl_cycle(
        graph_after,
        "Зроби переказ до резерву",
        "mas-hitl-approve",
        approve,
    )

    assert result["status"] == "completed"
    assert interrupt_payload["tool_name"] == "transfer_to_savings"
    assert interrupt_payload["call_id"] == "mas-hitl-transfer"
    assert interrupt_payload["agent_name"] == "billing"
    assert interrupt_payload["args"]["amount"] == 250.0
    assert calls == [
        {
            "amount": 250.0,
            "destination_account": "Резерв",
            "reason": "Поповнення заощаджень",
        }
    ]

    run_hitl_cycle(
        graph_after,
        "Зроби переказ до резерву",
        "mas-hitl-approve",
        approve,
    )
    assert len(calls) == 1
    saver_after.conn.close()


def test_reject_never_executes(tmp_path) -> None:
    calls: list[dict[str, object]] = []
    graph, saver = _graph(tmp_path / "mas-hitl-reject.db", _transfer_tool(calls))

    result = run_hitl_cycle(
        graph,
        "Зроби переказ",
        "mas-hitl-reject",
        lambda _payload: {
            "decision": "reject",
            "reason": "Потрібна додаткова перевірка.",
        },
    )

    assert result["status"] == "completed"
    assert "Потрібна додаткова перевірка" in " ".join(result["results"])
    assert calls == []
    saver.conn.close()


def test_edit_executes_only_validated_replacement(tmp_path) -> None:
    calls: list[dict[str, object]] = []
    graph, saver = _graph(tmp_path / "mas-hitl-edit.db", _transfer_tool(calls))

    result = run_hitl_cycle(
        graph,
        "Зроби переказ",
        "mas-hitl-edit",
        lambda _payload: {
            "decision": "edit",
            "args": {
                "amount": 150.0,
                "destination_account": "Резерв",
                "reason": "Скориговане поповнення",
            },
        },
    )

    assert result["status"] == "completed"
    assert calls == [
        {
            "amount": 150.0,
            "destination_account": "Резерв",
            "reason": "Скориговане поповнення",
        }
    ]
    saver.conn.close()


def test_invalid_edit_and_wrong_role_never_execute(tmp_path) -> None:
    calls: list[dict[str, object]] = []
    tool = _transfer_tool(calls)
    graph, saver = _graph(tmp_path / "mas-hitl-invalid.db", tool)

    with pytest.raises(ValueError):
        run_hitl_cycle(
            graph,
            "Зроби переказ",
            "invalid-edit-zero",
            lambda _payload: {
                "decision": "edit",
                "args": {
                    "amount": 0.0,
                    "destination_account": "Резерв",
                    "reason": "Некоректна сума",
                },
            },
        )
    with pytest.raises(ValueError):
        run_hitl_cycle(
            graph,
            "Зроби переказ",
            "invalid-edit-missing-args",
            lambda _payload: {"decision": "edit"},
        )

    call = {
        "name": "transfer_to_savings",
        "args": {
            "amount": 250.0,
            "destination_account": "Резерв",
            "reason": "Поповнення заощаджень",
        },
        "id": "mas-hitl-transfer",
        "type": "tool_call",
    }
    node = make_risky_action_node(
        {"transfer_to_savings": tool},
        agent_name="researcher",
    )
    with pytest.raises(PermissionError):
        node(
            {
                "pending_risk": {
                    "name": call["name"],
                    "args": call["args"],
                    "call_id": call["id"],
                },
                "step_messages": [AIMessage(content="", tool_calls=[call])],
            }
        )

    assert calls == []
    saver.conn.close()


def test_approved_transfer_uses_mcp_stdio(tmp_path) -> None:
    mcp_tools = asyncio.run(load_finance_mcp_tools(MCP_SERVER_PATH))
    saver = get_sqlite_saver(str(tmp_path / "mas-hitl-mcp.db"))
    graph = build_mas_graph(
        _models(),
        tools={"billing": [mcp_tools["transfer_to_savings"]]},
        checkpointer=saver,
    )

    result = run_hitl_cycle(
        graph,
        "Зроби переказ",
        "mas-hitl-mcp-approve",
        lambda _payload: {"decision": "approve"},
    )

    trace = json.dumps(result["trajectory"], ensure_ascii=False)
    assert result["status"] == "completed"
    assert "simulated" in trace
    assert "mcp_stdio" in trace
    saver.conn.close()
