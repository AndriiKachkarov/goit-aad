import asyncio
import json
from pathlib import Path

import chromadb
import pytest

pytest.importorskip("ag2")

from ag2.events import ToolCallEvent
from ag2.testing import TestConfig

from knowledge import init_knowledge_base
from mas_ag2 import Ag2FinanceMAS

MCP_SERVER_PATH = Path(__file__).resolve().parents[1] / "mcp_server.py"


def _call(name: str, arguments: dict[str, object]) -> ToolCallEvent:
    return ToolCallEvent(name=name, arguments=json.dumps(arguments))


def _result(value: dict[str, object]) -> str:
    return json.dumps(value, ensure_ascii=False)


def _mas(
    *,
    route: str,
    handoff: str | None = None,
    mcp_server_path: Path = MCP_SERVER_PATH,
) -> Ag2FinanceMAS:
    return Ag2FinanceMAS(
        mcp_server_path=mcp_server_path,
        agent_configs={
            "supervisor": TestConfig(
                _result({"action": route, "reasoning": "За наміром запиту."}),
                persistent=True,
            ),
            "handoff": TestConfig(
                _result(
                    {
                        "handoff": handoff,
                        "reasoning": "Потрібне довідкове продовження."
                        if handoff
                        else "Потрібні лише факти транзакцій.",
                    }
                ),
                persistent=True,
            ),
            "tech": TestConfig(
                _call(
                    "query_transactions",
                    {
                        "start_date": "2026-10-01",
                        "end_date": "2026-10-31",
                        "category": "Продукти",
                    },
                ),
                "У жовтні на продукти витрачено 3800.0 грн.",
                persistent=True,
            ),
            "billing": TestConfig(
                _call("check_budget_status", {"month": "2026-10"}),
                _call(
                    "summarize_spending",
                    {"start_date": "2026-10-01", "end_date": "2026-10-31"},
                ),
                "План спирається на перевірку лімітів і підсумок витрат.",
                persistent=True,
            ),
            "researcher": TestConfig(
                _call("search_knowledge", {"query": "Правило 50/30/20"}),
                "Правило 50/30/20 розподіляє дохід між потребами, бажаннями та заощадженнями.",
                persistent=True,
            ),
        },
    )


def test_ag2_three_routes_use_real_agents_and_tools(tmp_path: Path) -> None:
    init_knowledge_base(
        client=chromadb.PersistentClient(path=str(tmp_path / "knowledge"))
    )

    tech = asyncio.run(
        _mas(route="tech").run(
            "Скільки витрачено на продукти в жовтні 2026?",
            session_id="ag2-tech",
        )
    )
    billing = asyncio.run(
        _mas(route="billing").run(
            "Склади план оптимізації бюджету за жовтень 2026.",
            session_id="ag2-billing",
        )
    )
    researcher = asyncio.run(
        _mas(route="researcher").run(
            "Поясни правило 50/30/20.",
            session_id="ag2-researcher",
        )
    )

    assert tech.status == billing.status == researcher.status == "completed"
    assert "3800.0" in tech.answer
    assert tech.verified_transaction_summary["total"] == 3800.0
    assert "tech" in tech.agents_used
    assert "query_transactions" in tech.tools_called
    assert "billing" in billing.agents_used
    assert {"check_budget_status", "summarize_spending"} <= set(billing.tools_called)
    assert "researcher" in researcher.agents_used
    assert "search_knowledge" in researcher.tools_called
    assert any(
        "50/30/20" in document for document in researcher.retrieved_documents
    )
    assert "50/30/20" in researcher.answer


def test_ag2_handoff_happens_once_after_successful_tech(tmp_path: Path) -> None:
    init_knowledge_base(
        client=chromadb.PersistentClient(path=str(tmp_path / "knowledge"))
    )
    result = asyncio.run(
        _mas(route="tech", handoff="researcher").run(
            "Скільки витрачено на продукти та як контролювати ці витрати?",
            session_id="ag2-handoff",
        )
    )

    assert result.status == "completed"
    assert "3800.0" in result.answer
    assert result.agents_used.count("researcher") == 1
    assert result.tools_called.count("search_knowledge") == 1
    handoffs = [
        event
        for event in result.events
        if event.get("event") == "handoff"
    ]
    assert len(handoffs) == 1
    assert handoffs[0]["from"] == "tech"
    assert handoffs[0]["to"] == "researcher"


def test_ag2_invalid_research_query_after_tech_is_not_completed(
    tmp_path: Path,
) -> None:
    init_knowledge_base(
        client=chromadb.PersistentClient(path=str(tmp_path / "knowledge"))
    )
    mas = _mas(route="tech", handoff="researcher")
    mas._agent_configs["researcher"] = TestConfig(
        _call("search_knowledge", {"query": ""}),
        "Не повинно завершитися успішно.",
        persistent=True,
    )

    result = asyncio.run(
        mas.run(
            "Скільки витрачено на продукти та як контролювати ці витрати?",
            session_id="ag2-invalid-research-query",
        )
    )

    assert result.status == "error"
    assert result.tools_called == ["query_transactions"]
    assert result.retrieved_documents == []
    assert not any(
        event.get("event") == "tool_call"
        and event.get("tool") == "search_knowledge"
        and event.get("status") == "completed"
        for event in result.events
    )


def test_invalid_route_and_mcp_failure_are_not_success(tmp_path: Path) -> None:
    init_knowledge_base(
        client=chromadb.PersistentClient(path=str(tmp_path / "knowledge"))
    )
    invalid_route = asyncio.run(
        _mas(route="unknown").run(
            "Скільки витрачено на продукти?",
            session_id="ag2-invalid-route",
        )
    )

    broken_server = tmp_path / "broken_mcp_server.py"
    broken_server.write_text("raise SystemExit(1)\n", encoding="utf-8")
    mcp_failure = asyncio.run(
        _mas(route="tech", mcp_server_path=broken_server).run(
            "Скільки витрачено на продукти?",
            session_id="ag2-mcp-failure",
        )
    )

    assert invalid_route.status == "error"
    assert invalid_route.tools_called == []
    assert mcp_failure.status == "error"
    assert mcp_failure.tools_called == []
