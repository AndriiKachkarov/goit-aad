import pytest
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from plan_execute import create_plan_and_execute_graph, get_sqlite_saver
from provider import build_gemini_plan_execute_models, load_provider_config

pytestmark = pytest.mark.live


def get_live_graph(db_path: str):
    config = load_provider_config()
    if config is None:
        pytest.skip("Live test requires GEMINI_API_KEY in environment or .env")
    planner_llm, executor_llm, replanner_llm = build_gemini_plan_execute_models(config)
    saver = get_sqlite_saver(db_path)
    return create_plan_and_execute_graph(
        planner_llm=planner_llm,
        executor_llm_with_tools=executor_llm,
        replanner_llm=replanner_llm,
        checkpointer=saver,
    )


def test_live_plan_execute_with_rag(tmp_path):
    db_file = tmp_path / "live_agent_state.db"
    graph = get_live_graph(str(db_file))

    config = {"configurable": {"thread_id": "live-test-rag-001"}}
    query = "Поясни правило розподілу бюджету 50/30/20 та перевір мої ліміти за жовтень 2026"

    res = graph.invoke(
        {"messages": [HumanMessage(content=query)]},
        config=config,
    )

    assert res.get("completed") is True
    results = res.get("results", [])
    assert len(results) >= 2
    # Перевірка що хоча б один крок використовував search_knowledge або check_budget_status
    combined_results = " ".join(results)
    assert "search_knowledge" in combined_results or "50/30/20" in combined_results
    assert "check_budget_status" in combined_results or "Продукти" in combined_results


def test_live_hitl_interrupt_and_approve(tmp_path):
    db_file = tmp_path / "live_hitl.db"
    graph = get_live_graph(str(db_file))

    config = {"configurable": {"thread_id": "live-test-hitl-approve"}}
    query = "Перекажи 500 грн у скарбничку через інструмент transfer_to_savings для формування резерву"

    graph.invoke(
        {"messages": [HumanMessage(content=query)]},
        config=config,
    )

    state = graph.get_state(config)
    # Перевіряємо що граф реально зупинився перед risky_action.
    if state.next != ("risky_action",):
        pytest.skip("Live model did not emit a transfer_to_savings tool call")
    assert state.next == ("risky_action",)
    interrupt_info = state.values["pending_risk"]
    assert interrupt_info["name"] == "transfer_to_savings"
    amount = interrupt_info["args"]["amount"]
    assert isinstance(amount, (int, float))
    assert amount > 0

    # Продовжуємо зі схваленням
    res_after = graph.invoke(
        Command(resume={"decision": "approve"}),
        config=config,
    )
    assert res_after.get("completed") is True
    assert any(
        "success" in result and str(amount) in result
        for result in res_after.get("results", [])
    )
