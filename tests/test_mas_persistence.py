import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import run_mas
from agent import AgentAnswer
from guardrails import RateLimiter
from mas_langgraph import MASModels, build_mas_graph
from plan_execute import get_sqlite_saver


class CountingRouter:
    def __init__(self) -> None:
        self.calls = 0
        self.initial_calls = 0

    def invoke(self, prompt: str) -> dict[str, str]:
        self.calls += 1
        self.initial_calls += "HANDOFF_DECISION" not in prompt
        return {"action": "tech", "reasoning": "Потрібна аналітика транзакцій."}


class HandoffRouter:
    def __init__(self) -> None:
        self.calls = 0

    def invoke(self, _prompt: str) -> dict[str, str | None]:
        self.calls += 1
        return {"handoff": None, "reasoning": "Передача не потрібна."}


class BoundTechChat:
    def invoke(self, messages: list[object]) -> AIMessage:
        if any(isinstance(message, ToolMessage) for message in messages):
            return AIMessage(content="Аналіз завершено.")
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "query_transactions",
                    "args": {
                        "start_date": "2026-10-01",
                        "end_date": "2026-10-31",
                        "category": "Продукти",
                    },
                    "id": "resume-query",
                    "type": "tool_call",
                }
            ],
        )


class CheckpointChat:
    def bind_tools(self, tools: list[object]) -> BoundTechChat:
        return BoundTechChat()


class CheckpointFormatter:
    def invoke(self, payload: dict[str, object]) -> AgentAnswer:
        return AgentAnswer(
            answer="У жовтні на Продукти витрачено 3800.0 грн.",
            confidence=1.0,
            sources=list(payload["tools_used"]),
        )


class UnusedModel:
    def invoke(self, _payload: object) -> object:
        raise AssertionError("Цей агент не має викликатися у tech checkpoint-тесті")


def _models(router: CountingRouter) -> MASModels:
    return MASModels(
        router=router,
        handoff_router=HandoffRouter(),
        chat=CheckpointChat(),
        formatter=CheckpointFormatter(),
        planner=UnusedModel(),
        executor=UnusedModel(),
        replanner=UnusedModel(),
    )


def test_restart_resumes_same_thread_without_reroute(tmp_path) -> None:
    db_path = tmp_path / "agent_state.db"
    config = {"configurable": {"thread_id": "resume-tech"}}
    limiter = RateLimiter(max_calls=1)
    router_before = CountingRouter()
    saver_before = get_sqlite_saver(str(db_path))
    graph_before = build_mas_graph(
        _models(router_before),
        checkpointer=saver_before,
        interrupt_after=["supervisor"],
        rate_limiter=limiter,
    )

    paused = graph_before.invoke(
        {"messages": [HumanMessage(content="Скільки витрачено на Продукти?")]},
        config=config,
    )

    assert paused["current_agent"] == "tech"
    assert router_before.calls == 1
    saver_before.conn.close()

    router_after = CountingRouter()
    saver_after = get_sqlite_saver(str(db_path))
    models_after = _models(router_after)
    graph_after = build_mas_graph(
        models_after,
        checkpointer=saver_after,
        rate_limiter=limiter,
    )
    resumed = graph_after.invoke(None, config=config)

    assert router_after.initial_calls == 0
    assert router_after.calls == 0
    assert models_after.handoff_router.calls == 1
    assert resumed["current_agent"] == "tech"
    assert "3800.0" in " ".join(resumed["results"])
    assert not graph_after.get_state(
        {"configurable": {"thread_id": "different-thread"}}
    ).values
    saver_after.conn.close()


def test_offline_demo_artifacts(tmp_path) -> None:
    run_mas.run_demonstrations(tmp_path)

    payload = json.loads((tmp_path / "trajectory.json").read_text(encoding="utf-8"))
    runs = payload["runs"]
    assert {run["test_id"] for run in runs} >= {
        "MAS-TECH",
        "MAS-BILLING",
        "MAS-RESEARCHER",
    }
    assert all(
        run["status"] == "completed"
        for run in runs
        if run["test_id"] in {"MAS-TECH", "MAS-BILLING", "MAS-RESEARCHER"}
    )
    assert {
        "query_transactions",
        "check_budget_status",
        "search_knowledge",
    } <= {
        name
        for run in runs
        for name in run["tools_used"]
    }
    assert all(
        event.get("agent_name")
        for run in runs
        for event in run["trajectory"]
    )
    assert (tmp_path / "agent_state.db").is_file()
    assert (tmp_path / "chroma_db").is_dir()


def test_live_demo_rejects_missing_provider_config(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(run_mas, "load_provider_config", lambda: None)

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        run_mas.run_demonstrations(tmp_path, live=True)
