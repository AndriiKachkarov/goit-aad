import asyncio
import json
from pathlib import Path

from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool

import run_mas
from agent import AgentAnswer, build_graph, run_query
from mcp_client import (
    load_finance_mcp_tools,
    read_budget_rules,
    render_budget_review,
)
from safety import RunConfig
from tools_legacy import QueryTransactionsInput

MCP_SERVER_PATH = Path(__file__).resolve().parents[1] / "mcp_server.py"


def _tool_calls(run: dict[str, object]) -> list[dict[str, object]]:
    return [
        call
        for event in run["trajectory"]
        if event["node_name"] in {"tools", "executor"}
        for call in event["tool_calls"]
    ]


def test_two_mas_queries_call_stdio_tools(tmp_path) -> None:
    run_mas.run_demonstrations(tmp_path, use_mcp=True)

    payload = json.loads((tmp_path / "trajectory.json").read_text(encoding="utf-8"))
    runs = {run["test_id"]: run for run in payload["runs"]}
    tech_calls = _tool_calls(runs["MAS-TECH"])
    billing_calls = _tool_calls(runs["MAS-BILLING"])
    researcher_calls = _tool_calls(runs["MAS-RESEARCHER"])

    assert runs["MAS-TECH"]["status"] == "completed"
    assert runs["MAS-BILLING"]["status"] == "completed"
    assert any(
        call["name"] == "query_transactions"
        and call["transport"] == "mcp_stdio"
        for call in tech_calls
    )
    assert any(
        call["name"] == "check_budget_status"
        and call["transport"] == "mcp_stdio"
        for call in billing_calls
    )
    assert "3800.0" in json.dumps(runs["MAS-TECH"]["trajectory"])
    assert "300.0" in json.dumps(runs["MAS-BILLING"]["trajectory"])
    researcher_trace = json.dumps(runs["MAS-RESEARCHER"]["trajectory"])
    assert {call["name"] for call in researcher_calls} == {"search_knowledge"}
    assert "finance://budget-rules" in researcher_trace
    assert "2026-10" in researcher_trace
    assert (tmp_path / "chroma_db").is_dir()
    assert {
        "MAS-HITL-APPROVE",
        "MAS-HITL-REJECT",
        "MAS-HITL-EDIT",
    } <= runs.keys()

    approved_trace = json.dumps(runs["MAS-HITL-APPROVE"]["trajectory"])
    rejected_trace = json.dumps(runs["MAS-HITL-REJECT"]["trajectory"])
    approved_event = next(
        event
        for event in runs["MAS-HITL-APPROVE"]["trajectory"]
        if event["node_name"] == "risky_action"
    )
    rejected_event = next(
        event
        for event in runs["MAS-HITL-REJECT"]["trajectory"]
        if event["node_name"] == "risky_action"
    )
    edited_event = next(
        event
        for event in runs["MAS-HITL-EDIT"]["trajectory"]
        if event["node_name"] == "risky_action"
    )
    assert '"transport": "mcp_stdio"' in approved_trace
    assert json.loads(approved_event["output"]["result"])["data"]["simulated"] is True
    assert "decision=reject" in rejected_trace
    assert rejected_event["output"]["result"] is None
    assert "transfer_to_savings" not in runs["MAS-HITL-REJECT"]["tools_used"]
    assert edited_event["output"]["args"]["amount"] == 150.0
    assert json.loads(edited_event["output"]["result"])["data"]["amount"] == 150.0


def test_stdio_failure_has_no_local_fallback(tmp_path: Path) -> None:
    local_calls: list[dict[str, object]] = []

    def local_fallback(**kwargs: object) -> str:
        local_calls.append(kwargs)
        return '{"status":"success","data":{"total":3800.0}}'

    local_tool = StructuredTool.from_function(
        name="query_transactions",
        description="Local fallback spy.",
        func=local_fallback,
        args_schema=QueryTransactionsInput,
    )
    launcher = tmp_path / "finance_server.py"
    launcher.write_text(
        "import runpy\nimport sys\n"
        f"sys.path.insert(0, {str(MCP_SERVER_PATH.parent)!r})\n"
        f"runpy.run_path({str(MCP_SERVER_PATH)!r}, run_name='__main__')\n",
        encoding="utf-8",
    )
    mcp_tools = asyncio.run(load_finance_mcp_tools(launcher))
    launcher.write_text("raise SystemExit(1)\n", encoding="utf-8")
    adapter = mcp_tools["query_transactions"]
    role_tools = run_mas._replace_role_tools(
        {"tech": [local_tool]},
        {"query_transactions": adapter},
    )

    assert role_tools["tech"] == (adapter,)
    arguments = {
        "start_date": "2026-10-01",
        "end_date": "2026-10-31",
        "category": "Продукти",
    }

    class CallingModel:
        def invoke(self, _messages: object) -> AIMessage:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "query_transactions",
                        "args": arguments,
                        "id": "mcp-failure",
                        "type": "tool_call",
                    }
                ],
            )

    class Formatter:
        def invoke(self, _payload: object) -> AgentAnswer:
            return AgentAnswer(answer="Tool failure.", confidence=0.0, sources=[])

    result = run_query(
        build_graph(CallingModel(), Formatter(), tools=role_tools["tech"]),
        "Query products",
        RunConfig(),
        "MCP-FAILURE",
    )

    assert result["status"] == "tool_error"
    assert "closed" in result["error"].lower()
    assert local_calls == []
    assert adapter.metadata["transport"] == "mcp_stdio"


def test_reads_resource_and_renders_prompt_over_stdio() -> None:
    rules = asyncio.run(read_budget_rules(MCP_SERVER_PATH))
    prompt = asyncio.run(
        render_budget_review(
            MCP_SERVER_PATH,
            period="2026-10",
            focus="Продукти",
        )
    )

    assert "Загальне правило" in rules
    assert "50/30/20" in rules
    assert "2026-10" in prompt
    assert "Продукти" in prompt


def test_loads_external_finance_tools_over_stdio() -> None:
    tools = asyncio.run(load_finance_mcp_tools(MCP_SERVER_PATH))

    assert set(tools) == {
        "query_transactions",
        "summarize_spending",
        "check_budget_status",
        "transfer_to_savings",
    }
    assert all(tool.metadata["transport"] == "mcp_stdio" for tool in tools.values())
    assert tools["query_transactions"].args_schema is QueryTransactionsInput
