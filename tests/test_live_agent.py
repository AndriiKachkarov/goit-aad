import json
from pathlib import Path
from typing import Any

import pytest
from langgraph.graph.state import CompiledStateGraph

from agent import build_graph, run_query
from logger import write_trajectory
from provider import build_gemini_models, load_provider_config
from safety import RunConfig


pytestmark = pytest.mark.live


def live_graph() -> CompiledStateGraph:
    config = load_provider_config()
    if config is None:
        pytest.fail(
            "Live Gemini tests require GEMINI_API_KEY and "
            "LLM_MODEL or GEMINI_MODEL"
        )
    agent_model, finalizer = build_gemini_models(config)
    return build_graph(agent_model, finalizer)


def tool_payloads(result: dict[str, Any]) -> list[dict[str, Any]]:
    return [json.loads(output) for output in result["tool_outputs"]]


def test_live_simple_query_uses_transactions_tool(tmp_path: Path) -> None:
    result = run_query(
        live_graph(),
        "Скільки я витратив на Продукти у жовтні 2026?",
        RunConfig(timeout_seconds=60.0),
        "LIVE-SIMPLE",
    )
    assert result["status"] == "completed"
    assert "query_transactions" in result["tools_used"]
    assert "3800" in result["final_answer"]["answer"]

    path = tmp_path / "trajectory.json"
    write_trajectory([result], path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    events = [
        event
        for run in payload["runs"]
        for event in run["trajectory"]
    ]
    assert events
    assert {"agent", "tools", "formatter"} <= {
        event["node_name"] for event in events
    }


def test_live_medium_case_uses_two_tools() -> None:
    result = run_query(
        live_graph(),
        (
            "Підсумуй витрати на Продукти за жовтень 2026 року, а потім "
            "окремо перевір, чи перевищила ця категорія бюджетний ліміт. "
            "Для відповіді обов'язково використай два tools: "
            "summarize_spending для фактичної суми та check_budget_status "
            "для перевірки ліміту. Назви суму і величину перевищення."
        ),
        RunConfig(timeout_seconds=60.0),
        "LIVE-MEDIUM-BUDGET",
    )
    assert result["status"] == "completed"
    assert {"summarize_spending", "check_budget_status"} <= set(
        result["tools_used"]
    )
    assert "3800" in result["final_answer"]["answer"]
    assert "300" in result["final_answer"]["answer"]


def test_live_budget_audit_uses_budget_tool() -> None:
    result = run_query(
        live_graph(),
        (
            "Стисло зроби аудит бюджету за жовтень 2026 року: назви загальну "
            "суму, кількість транзакцій, категорії з перевищенням ліміту "
            "та розмір кожного перевищення. Не перераховуй кожну транзакцію."
        ),
        RunConfig(timeout_seconds=60.0),
        "LIVE-AUDIT",
    )
    assert result["status"] == "completed"
    assert "check_budget_status" in result["tools_used"]
    payloads = tool_payloads(result)
    summary = next(payload for payload in payloads if "by_category" in payload)
    assert summary["total"] == 8000.0
    assert summary["count"] == 9

    budget = next(payload for payload in payloads if "categories" in payload)
    overages = {
        item["category"]: item["difference"]
        for item in budget["categories"]
        if item["exceeded"]
    }
    assert overages == {"Продукти": 300.0, "Розваги": 200.0}

    answer = result["final_answer"]["answer"]
    assert "8000" in answer
    assert "Продукти" in answer
    assert "Розваги" in answer
    assert "300" in answer
    assert "200" in answer
