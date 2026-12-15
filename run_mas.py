"""Offline/live runner для демонстрацій supervisor MAS."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import BaseTool

import knowledge
from agent import AgentAnswer
from guardrails import RateLimiter
from hitl import run_hitl_cycle
from mas_langgraph import (
    ROLE_PROMPTS,
    ROLE_TOOLS,
    AgentRole,
    MASModels,
    build_mas_graph,
)
from mcp_client import (
    load_finance_mcp_tools,
    read_budget_rules,
    render_budget_review,
)
from observability import run_traced, tracing_scope
from plan_execute import Plan, ReplanDecision, get_sqlite_saver
from provider import build_gemini_mas_models, load_provider_config
from trajectory_logger import write_mas_trajectory

MCP_SERVER_PATH = Path(__file__).with_name("mcp_server.py")


class _OfflineRouter:
    def __init__(self, *, handoff_to_researcher: bool = False) -> None:
        self.handoff_to_researcher = handoff_to_researcher

    def invoke(self, prompt: str) -> dict[str, str | None]:
        if "HANDOFF_DECISION" in prompt:
            query = prompt.rsplit(
                "Оригінальний запит користувача:", 1
            )[-1].split("Стислий фінансовий результат:", 1)[0].casefold()
            derived_handoff = (
                any(
                    term in query
                    for term in (
                        "витрат",
                        "витрач",
                        "транзакц",
                        "платіж",
                        "списан",
                    )
                )
                and any(
                    term in query
                    for term in ("рекоменда", "контрол", "порад", "правил")
                )
            )
            should_handoff = self.handoff_to_researcher or derived_handoff
            return {
                "reasoning": (
                    "Довідкове продовження потрібне."
                    if should_handoff
                    else "Довідкове продовження не потрібне."
                ),
                "handoff": (
                    "researcher" if should_handoff else None
                ),
            }
        query = prompt.rsplit("Запит користувача:", 1)[-1].casefold()
        is_greeting = any(
            term in query for term in ("привіт", "добрий день", "вітаю")
        )
        is_transaction_fact = any(
            term in query
            for term in (
                "транзакц",
                "платіж",
                "списан",
                "покупк",
                "операц",
                "скільки",
                "які були",
                "загальна сума",
            )
        )
        is_plan_request = any(
            term in query
            for term in (
                "план",
                "бюджет",
                "розроб",
                "сформуй",
                "оптиміз",
                "ліміт",
                "переказ",
                "резерв",
            )
        )
        is_knowledge_request = any(
            term in query
            for term in (
                "50/30/20",
                "правил",
                "поясн",
                "довід",
                "що означ",
                "розкаж",
                "фінансової подуш",
            )
        )
        if is_greeting:
            role = "general"
        elif is_transaction_fact:
            role = "tech"
        elif is_plan_request:
            role = "billing"
        elif is_knowledge_request:
            role = "researcher"
        else:
            role = "general"
        return {
            "action": role,
            "reasoning": f"Запит відповідає спеціалізації {role}.",
        }


class _OfflineChat:
    def __init__(self, *, handoff_to_researcher: bool = False) -> None:
        self.handoff_to_researcher = handoff_to_researcher

    def bind_tools(self, tools: list[object]) -> _OfflineRoleChat:
        names = {str(getattr(tool, "name")) for tool in tools}
        role = (
            "researcher"
            if "search_knowledge" in names
            else "tech"
            if "query_transactions" in names
            else "general"
        )
        return _OfflineRoleChat(
            role,
            handoff_to_researcher=self.handoff_to_researcher,
        )


class _OfflineRoleChat:
    def __init__(
        self,
        role: str,
        *,
        handoff_to_researcher: bool = False,
    ) -> None:
        self.role = role
        self.handoff_to_researcher = handoff_to_researcher

    def invoke(self, messages: list[object]) -> AIMessage:
        if any(isinstance(message, ToolMessage) for message in messages):
            return AIMessage(content="Дані інструмента отримано.")
        if self.role == "general":
            return AIMessage(content="Вітаю! Чим можу допомогти?")
        if self.role == "researcher":
            human_message = next(
                (
                    message
                    for message in reversed(messages)
                    if getattr(message, "type", None) == "human"
                ),
                None,
            )
            query = str(getattr(human_message, "content", "правило 50/30/20"))
            if (
                "Довідкове продовження запиту:" in query
                and "продукт" in query.lower()
            ):
                query = "контроль витрат на продукти"
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_knowledge",
                        "args": {"query": query},
                        "id": "offline-rag",
                        "type": "tool_call",
                    }
                ],
            )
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
                    "id": "offline-transactions",
                    "type": "tool_call",
                }
            ],
        )


class _OfflineFormatter:
    def invoke(self, payload: dict[str, Any]) -> AgentAnswer:
        messages = payload.get("messages", [])
        tool_outputs = [
            json.loads(str(message.content))
            for message in messages
            if isinstance(message, ToolMessage)
        ]
        used = payload.get("tools_used", [])

        if "query_transactions" in used:
            data = next(
                item["data"]
                for item in tool_outputs
                if item.get("status") == "success"
            )
            answer = (
                f"За жовтень на {data['transactions'][0]['category']} витрачено "
                f"{data['total']:.2f} грн у {data['count']} операціях."
            )
        elif "search_knowledge" in used:
            data = next(
                item["data"]
                for item in tool_outputs
                if item.get("status") == "success"
            )
            documents = data.get("documents", [])
            answer = str(documents[0]) if documents else "Довідкових документів не знайдено."
        else:
            answer = "Вітаю!"
        return AgentAnswer(answer=answer, confidence=1.0, sources=list(used))


class _OfflinePlanner:
    def invoke(self, _prompt: str) -> Plan:
        return Plan(
            goal="Перевірити та оптимізувати бюджет за жовтень",
            steps=[
                "Перевірити бюджетні ліміти за жовтень",
                "Підсумувати витрати за жовтень",
            ],
        )


class _OfflineExecutor:
    def bind_tools(self, _tools: list[object]) -> _OfflineExecutor:
        return self

    def invoke(self, messages: list[object]) -> AIMessage:
        if any(isinstance(message, ToolMessage) for message in messages):
            return AIMessage(content="Крок виконано за результатом tool.")
        prompt = "\n".join(str(getattr(message, "content", "")) for message in messages)
        if "Поточний крок (1/" in prompt:
            name, args = "check_budget_status", {"month": "2026-10"}
        else:
            name, args = "summarize_spending", {
                "start_date": "2026-10-01",
                "end_date": "2026-10-31",
            }
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": name,
                    "args": args,
                    "id": f"offline-{name}",
                    "type": "tool_call",
                }
            ],
        )


class _OfflineReplanner:
    def invoke(self, _prompt: str) -> ReplanDecision:
        return ReplanDecision(action="continue", reasoning="Виконати наступний крок.")


class _OfflineHITLPlanner:
    def invoke(self, _prompt: str) -> Plan:
        return Plan(
            goal="Переказати кошти після підтвердження",
            steps=[
                "Переказати 250 грн у резерв після схвалення",
                "Підсумувати результат переказу",
            ],
        )


class _OfflineHITLExecutor:
    def bind_tools(self, _tools: list[object]) -> _OfflineHITLExecutor:
        return self

    def invoke(self, messages: list[object]) -> AIMessage:
        if any(isinstance(message, ToolMessage) for message in messages):
            return AIMessage(content="Результат ризикової дії оброблено.")
        return AIMessage(
            content="Очікую на рішення людини.",
            tool_calls=[
                {
                    "name": "transfer_to_savings",
                    "args": {
                        "amount": 250.0,
                        "destination_account": "Резерв",
                        "reason": "Демонстрація HITL",
                    },
                    "id": "offline-hitl-transfer",
                    "type": "tool_call",
                }
            ],
        )


class _OfflineHITLReplanner:
    def invoke(self, _prompt: str) -> ReplanDecision:
        return ReplanDecision(action="finish", reasoning="Сценарій HITL завершено.")


def build_offline_models(
    *,
    handoff_to_researcher: bool = False,
) -> MASModels:
    """Створює повністю локальні сценарні моделі для відтворюваного демо."""
    return MASModels(
        router=_OfflineRouter(handoff_to_researcher=handoff_to_researcher),
        handoff_router=_OfflineRouter(
            handoff_to_researcher=handoff_to_researcher
        ),
        chat=_OfflineChat(handoff_to_researcher=handoff_to_researcher),
        formatter=_OfflineFormatter(),
        planner=_OfflinePlanner(),
        executor=_OfflineExecutor(),
        replanner=_OfflineReplanner(),
    )


def _replace_role_tools(
    role_tools: Mapping[AgentRole, Sequence[BaseTool]],
    mcp_tools: Mapping[str, BaseTool],
) -> dict[AgentRole, tuple[BaseTool, ...]]:
    return {
        role: tuple(mcp_tools.get(tool.name, tool) for tool in tools)
        for role, tools in role_tools.items()
    }


def _tools_from_trajectory(trajectory: list[dict[str, Any]]) -> list[str]:
    rejected_call_ids = {
        str(event.get("input", {}).get("call_id"))
        for event in trajectory
        if event.get("node_name") == "risky_action"
        and event.get("output", {}).get("decision") == "reject"
        and event.get("input", {}).get("call_id") is not None
    }
    return list(
        dict.fromkeys(
            str(call["name"])
            for event in trajectory
            for call in event.get("tool_calls", [])
            if "name" in call
            and str(call.get("id")) not in rejected_call_ids
        )
    )


def _run_record(
    test_id: str,
    result: dict[str, Any],
    elapsed_ms: float,
) -> dict[str, Any]:
    status = result.get("status", "error")
    if status != "completed":
        raise RuntimeError(
            f"MAS demonstration {test_id} failed with status={status}: "
            f"{' '.join(result.get('results', []))}"
        )
    trajectory = result.get("trajectory", [])
    tools_used = _tools_from_trajectory(trajectory)
    agent = str(result.get("current_agent", "unknown"))
    print(
        f"{test_id}: agent={agent}, status={status}, "
        f"tools={', '.join(tools_used) or 'none'}"
    )
    return {
        "test_id": test_id,
        "status": status,
        "stop_reason": status,
        "step_count": result.get("step_count", 0),
        "tools_used": tools_used,
        "elapsed_ms": elapsed_ms,
        "trajectory": trajectory,
    }


def _new_graph(
    db_path: Path,
    models: MASModels,
    *,
    interrupt_after: tuple[str, ...] = (),
    tools: Mapping[AgentRole, Sequence[BaseTool]] | None = None,
    role_prompts: Mapping[AgentRole, str] | None = None,
    rate_limiter: RateLimiter | None = None,
):
    saver = get_sqlite_saver(str(db_path))
    graph = build_mas_graph(
        models,
        checkpointer=saver,
        interrupt_after=interrupt_after,
        tools=tools,
        role_prompts=role_prompts,
        rate_limiter=rate_limiter,
    )
    return graph, saver


def _run_demonstrations(
    output_dir: Path,
    *,
    live: bool = False,
    use_mcp: bool = False,
) -> None:
    """Генерує demo артефакти та демонструє checkpoint restart/resume."""
    if live:
        provider_config = load_provider_config()
        if provider_config is None:
            raise RuntimeError(
                "Для live режиму потрібні GEMINI_API_KEY і GEMINI_MODEL."
            )
        models = build_gemini_mas_models(provider_config)
    else:
        models = build_offline_models()

    role_tools = None
    role_prompts = None
    if use_mcp:
        mcp_tools = asyncio.run(load_finance_mcp_tools(MCP_SERVER_PATH))
        budget_rules = asyncio.run(read_budget_rules(MCP_SERVER_PATH))
        budget_review = asyncio.run(
            render_budget_review(
                MCP_SERVER_PATH,
                period="2026-10",
                focus="Продукти",
            )
        )
        role_tools = _replace_role_tools(ROLE_TOOLS, mcp_tools)
        role_tools = {
            **role_tools,
            "billing": (
                *role_tools["billing"],
                mcp_tools["transfer_to_savings"],
            ),
        }
        role_prompts = {
            "researcher": (
                f"{ROLE_PROMPTS['researcher']}\n\n"
                "MCP resource finance://budget-rules:\n"
                f"{budget_rules}\n\n"
                "MCP prompt budget_review:\n"
                f"{budget_review}"
            )
        }
        print(f"MCP resource finance://budget-rules:\n{budget_rules}")
        print(f"MCP prompt budget_review:\n{budget_review}")

    output_dir.mkdir(parents=True, exist_ok=True)
    db_path = output_dir / "agent_state.db"
    knowledge_path = output_dir / "chroma_db"
    previous_collection = knowledge._GLOBAL_COLLECTION
    runs: list[dict[str, Any]] = []
    rate_limiter = RateLimiter()

    try:
        knowledge.init_knowledge_base(knowledge_path)
        query = "Скільки витрачено на Продукти у жовтні 2026?"
        config = {"configurable": {"thread_id": "mas-demo-tech"}}
        graph, saver = _new_graph(
            db_path,
            models,
            interrupt_after=("supervisor",),
            tools=role_tools,
            role_prompts=role_prompts,
            rate_limiter=rate_limiter,
        )
        started = time.perf_counter()
        try:
            graph.invoke(
                {"messages": [{"role": "user", "content": query}]},
                config=config,
            )
        finally:
            saver.conn.close()

        graph, saver = _new_graph(
            db_path,
            models,
            tools=role_tools,
            role_prompts=role_prompts,
            rate_limiter=rate_limiter,
        )
        try:
            result = graph.invoke(None, config=config)
            runs.append(
                _run_record(
                    "MAS-TECH",
                    result,
                    (time.perf_counter() - started) * 1000,
                )
            )

            demonstrations = [
                (
                    "MAS-BILLING",
                    "Склади план оптимізації бюджету за жовтень 2026.",
                    "mas-demo-billing",
                ),
                (
                    "MAS-RESEARCHER",
                    "Що таке правило 50/30/20?",
                    "mas-demo-researcher",
                )
            ]
            for test_id, query, thread_id in demonstrations:
                started = time.perf_counter()
                result = graph.invoke(
                    {"messages": [{"role": "user", "content": query}]},
                    config={"configurable": {"thread_id": thread_id}},
                )
                runs.append(
                    _run_record(
                        test_id,
                        result,
                        (time.perf_counter() - started) * 1000,
                    )
                )
            if use_mcp:
                hitl_models = build_offline_models()
                hitl_models.planner = _OfflineHITLPlanner()
                hitl_models.executor = _OfflineHITLExecutor()
                hitl_models.replanner = _OfflineHITLReplanner()
                hitl_graph = build_mas_graph(
                    hitl_models,
                    checkpointer=saver,
                    tools=role_tools,
                    role_prompts=role_prompts,
                    rate_limiter=rate_limiter,
                )
                hitl_query = (
                    "Склади план оптимізації бюджету з переказом у резерв."
                )
                hitl_scenarios = [
                    (
                        "MAS-HITL-APPROVE",
                        "mas-demo-hitl-approve",
                        {"decision": "approve"},
                    ),
                    (
                        "MAS-HITL-REJECT",
                        "mas-demo-hitl-reject",
                        {
                            "decision": "reject",
                            "reason": "Демо-відмова оператора.",
                        },
                    ),
                    (
                        "MAS-HITL-EDIT",
                        "mas-demo-hitl-edit",
                        {
                            "decision": "edit",
                            "args": {
                                "amount": 150.0,
                                "destination_account": "Резерв",
                                "reason": "Демонстрація скоригованої суми",
                            },
                        },
                    ),
                ]
                for test_id, thread_id, decision in hitl_scenarios:
                    started = time.perf_counter()

                    def decision_handler(
                        payload: dict[str, Any],
                        selected_decision: dict[str, Any] = decision,
                    ) -> dict[str, Any]:
                        if (
                            payload.get("tool_name") != "transfer_to_savings"
                            or payload.get("agent_name") != "billing"
                        ):
                            raise RuntimeError(
                                "Unexpected HITL approval payload in demo."
                            )
                        return selected_decision

                    result = run_hitl_cycle(
                        hitl_graph,
                        hitl_query,
                        thread_id,
                        decision_handler,
                    )
                    runs.append(
                        _run_record(
                            test_id,
                            result,
                            (time.perf_counter() - started) * 1000,
                        )
                    )
            write_mas_trajectory(runs, output_dir / "trajectory.json")
            print(
                "Resume підтверджено для "
                f"thread_id={config['configurable']['thread_id']}."
            )
        finally:
            saver.conn.close()
    finally:
        knowledge._GLOBAL_COLLECTION = previous_collection


def run_demonstrations(
    output_dir: Path,
    *,
    live: bool = False,
    use_mcp: bool = False,
) -> None:
    """Запускає demo в ізольованому offline або явно opted-in trace scope."""
    if live:
        load_dotenv()
    with tracing_scope(live=live) as settings:
        if live and settings.enabled:
            _, trace_id = run_traced(
                "MAS live demonstration",
                lambda: _run_demonstrations(
                    output_dir,
                    live=live,
                    use_mcp=use_mcp,
                ),
                metadata={"use_mcp": use_mcp},
            )
            if trace_id is not None:
                print(f"LangSmith trace id: {trace_id}")
        else:
            _run_demonstrations(
                output_dir,
                live=live,
                use_mcp=use_mcp,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--mcp", action="store_true")
    args = parser.parse_args()
    run_demonstrations(args.output_dir, live=args.live, use_mcp=args.mcp)


if __name__ == "__main__":
    main()
