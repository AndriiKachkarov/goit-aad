from __future__ import annotations

import re
from pathlib import Path
from typing import Any
from unittest.mock import Mock

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from agent import AgentAnswer, build_graph, run_query
from knowledge import init_knowledge_base
from logger import write_test_results, write_trajectory
from plan_execute import (
    DEFAULT_DB_PATH,
    Plan,
    ReplanDecision,
    create_plan_and_execute_graph,
    get_sqlite_saver,
)
from provider import build_gemini_plan_execute_models, load_provider_config
from safety import RunConfig


class MockPlanner:
    def __init__(self, steps: list[str]):
        self.steps = steps

    def invoke(self, _prompt: str):
        return Plan(goal="Фінансовий аналіз та оптимізація", steps=self.steps)


class DemoScenarioExecutor:
    """Детерміновано повертає відповідь, підготовлену для поточного кроку."""

    def __init__(self, responses: list[AIMessage]):
        self.responses = responses
        self._step_invocations: dict[int, int] = {}

    def invoke(self, prompt: object) -> AIMessage:
        prompt_text = (
            prompt
            if isinstance(prompt, str)
            else "\n".join(
                str(getattr(message, "content", message))
                for message in prompt  # type: ignore[union-attr]
            )
        )
        step_match = re.search(r"Поточний крок \((\d+)/", prompt_text)
        if step_match is None:
            raise ValueError("DemoScenarioExecutor не знайшов номер поточного кроку")

        step_number = int(step_match.group(1))
        try:
            response = self.responses[step_number - 1]
        except IndexError as error:
            raise ValueError(
                f"Для кроку {step_number} не підготовлено fallback-відповідь"
            ) from error

        invocation = self._step_invocations.get(step_number, 0)
        self._step_invocations[step_number] = invocation + 1
        if invocation and response.tool_calls:
            return AIMessage(content=f"Крок {step_number} завершено.")
        return response


class DemoReplanner:
    """Повертає рішення replanner у визначеному порядку."""

    def __init__(self, decisions: list[ReplanDecision]):
        self.decisions = decisions
        self.idx = 0

    def invoke(self, _prompt: str) -> ReplanDecision:
        if self.idx >= len(self.decisions):
            return ReplanDecision(
                action="finish",
                reasoning="Усі підготовлені для демонстрації кроки виконано.",
            )
        decision = self.decisions[self.idx]
        self.idx += 1
        return decision


def _demo_tool_response(
    content: str, name: str, args: dict[str, Any], call_id: str
) -> AIMessage:
    message = AIMessage(content=content)
    message.tool_calls = [{"name": name, "args": args, "id": call_id}]
    return message


def _demo_multi_tool_response(
    calls: list[tuple[str, dict[str, Any], str]],
) -> AIMessage:
    message = AIMessage(content="")
    message.tool_calls = [
        {"name": name, "args": args, "id": call_id}
        for name, args, call_id in calls
    ]
    return message


def print_banner(title: str):
    print("\n" + "=" * 70)
    print(f" {title} ")
    print("=" * 70)


def _guard_tool_call(call_id: str) -> dict[str, Any]:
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


class _DemoReactAgent:
    def __init__(self, responses: list[AIMessage]):
        self.responses = responses
        self.index = 0

    def invoke(self, _messages: object) -> AIMessage:
        response = self.responses[self.index]
        self.index += 1
        return response


class _AdvancingClock:
    def __init__(self) -> None:
        self.value = 0.0

    def __call__(self) -> float:
        return self.value


class _TimeoutAgent:
    def __init__(self, clock: _AdvancingClock) -> None:
        self.clock = clock

    def invoke(self, _messages: object) -> AIMessage:
        self.clock.value = 121.0
        return AIMessage(content="Запізніла відповідь.")


class _RepeatingToolAgent:
    def __init__(self) -> None:
        self.calls = 0

    def invoke(self, _messages: object) -> AIMessage:
        self.calls += 1
        return AIMessage(
            content="",
            tool_calls=[_guard_tool_call(f"loop-{self.calls}")],
        )


def _demo_finalizer(_payload: dict[str, object]) -> AgentAnswer:
    return AgentAnswer(
        answer="Демонстраційний результат сформовано.",
        confidence=1.0,
        sources=[],
    )


def _react_demo_result(
    responses: list[AIMessage],
    query: str,
    test_id: str,
    config: RunConfig | None = None,
) -> dict[str, Any]:
    return run_query(
        build_graph(_DemoReactAgent(responses), _demo_finalizer),
        query,
        config or RunConfig(),
        test_id,
    )


def _guard_demonstration_runs() -> list[dict[str, Any]]:
    max_steps_result = run_query(
        build_graph(_DemoReactAgent([AIMessage(
            content="",
            tool_calls=[_guard_tool_call("max-steps")],
        )]), Mock()),
        "Демонстрація max_steps",
        RunConfig(max_steps=1),
        "GUARD-MAX-STEPS",
    )

    timeout_clock = _AdvancingClock()
    timeout_result = run_query(
        build_graph(_TimeoutAgent(timeout_clock), Mock(), clock=timeout_clock),
        "Демонстрація timeout",
        RunConfig(timeout_seconds=120.0),
        "GUARD-TIMEOUT",
        clock=timeout_clock,
    )

    loop_result = run_query(
        build_graph(_RepeatingToolAgent(), Mock()),
        "Демонстрація loop detection",
        RunConfig(),
        "GUARD-LOOP",
    )
    return [max_steps_result, timeout_result, loop_result]


def run_react_demonstrations(
    trajectory_path: Path | str = "trajectory.json",
    results_path: Path | str = "test_results.json",
) -> list[dict[str, Any]]:
    simple = _react_demo_result(
        [
            _demo_tool_response(
                "",
                "query_transactions",
                {
                    "start_date": "2026-10-01",
                    "end_date": "2026-10-31",
                    "category": "Продукти",
                },
                "simple-1",
            ),
            AIMessage(content="Готово."),
        ],
        "Скільки витрачено на продукти?",
        "DEMO-SIMPLE",
    )
    medium = _react_demo_result(
        [
            _demo_tool_response(
                "",
                "summarize_spending",
                {"start_date": "2026-10-01", "end_date": "2026-10-31"},
                "medium-1",
            ),
            _demo_tool_response(
                "",
                "check_budget_status",
                {"month": "2026-10"},
                "medium-2",
            ),
            AIMessage(content="Готово."),
        ],
        "Підсумуй витрати й перевір ліміти.",
        "DEMO-MEDIUM",
    )
    complex_result = _react_demo_result(
        [
            _demo_tool_response(
                "",
                "search_knowledge",
                {"query": "правило бюджетування 50/30/20"},
                "complex-1",
            ),
            _demo_tool_response(
                "",
                "check_budget_status",
                {"month": "2026-10"},
                "complex-2",
            ),
            AIMessage(content="Готово."),
        ],
        "Поясни правило 50/30/20 і перевір бюджет.",
        "DEMO-COMPLEX",
    )
    runs = [simple, medium, complex_result, *_guard_demonstration_runs()]
    write_trajectory(runs, Path(trajectory_path))
    write_test_results(
        {
            "provider": "offline",
            "model": "deterministic-demo",
            "summary": {"runs": len(runs)},
            "runs": runs,
        },
        Path(results_path),
    )
    return runs


def run_demonstrations(
    db_path: str = DEFAULT_DB_PATH,
    use_live_llm: bool = False,
    trajectory_path: Path | str = "trajectory.json",
    results_path: Path | str = "test_results.json",
    knowledge_path: Path | str | None = None,
):
    run_react_demonstrations(trajectory_path, results_path)
    print_banner("ДОМАШНЄ ЗАВДАННЯ №2: Plan-and-Execute з Memory, RAG та HITL")

    # 0. Ініціалізація бази знань ChromaDB
    print("[0/5] Ініціалізація доменної бази знань ChromaDB (≥8 документів)...")
    kb = init_knowledge_base(knowledge_path)
    print(f"-> База знань активна. Завантажено документів: {kb.count()}")

    provider_cfg = load_provider_config() if use_live_llm else None
    is_live = provider_cfg is not None

    if is_live:
        print(f"-> Режим: LIVE (провайдер Google Gemini, модель {provider_cfg.model})")
        planner_llm, executor_llm, replanner_llm = build_gemini_plan_execute_models(
            provider_cfg
        )
        saver = get_sqlite_saver(db_path)
        graph = create_plan_and_execute_graph(
            planner_llm=planner_llm,
            executor_llm_with_tools=executor_llm,
            replanner_llm=replanner_llm,
            checkpointer=saver,
        )
    else:
        print("-> Режим: DEMO (Mocked LLM, ключ GEMINI_API_KEY не знайдено)")
        planner_llm = MockPlanner(
            [
                "1. Отримати правила бюджету 50/30/20 і перевірити ліміти за жовтень 2026",
                "2. Повторно перевірити перевищення лімітів за жовтень 2026",
                "3. Підсумувати витрати за жовтень через summarize_spending",
            ]
        )
        executor_llm = DemoScenarioExecutor(
            [
                _demo_multi_tool_response(
                    [
                        (
                            "search_knowledge",
                            {"query": "правило 50 30 20 розподіл бюджету"},
                            "rag-1",
                        ),
                        (
                            "check_budget_status",
                            {"month": "2026-10"},
                            "rag-2",
                        ),
                    ]
                ),
                _demo_tool_response(
                    "Повторно перевіряю статус бюджету",
                    "check_budget_status",
                    {"month": "2026-10"},
                    "rag-3",
                ),
                _demo_tool_response(
                    "Підсумовую витрати",
                    "summarize_spending",
                    {"start_date": "2026-10-01", "end_date": "2026-10-31"},
                    "rag-4",
                ),
            ]
        )
        replanner_llm = DemoReplanner(
            [
                ReplanDecision(
                    action="continue",
                    reasoning="Довідкові правила отримано, переходимо до аудиту лімітів.",
                ),
                ReplanDecision(
                    action="continue",
                    reasoning="Ліміти перевірено, переходимо до підсумку витрат.",
                ),
            ]
        )
        saver = get_sqlite_saver(db_path)
        graph = create_plan_and_execute_graph(
            planner_llm=planner_llm,
            executor_llm_with_tools=executor_llm,
            replanner_llm=replanner_llm,
            checkpointer=saver,
        )

    # ─────────────────────────────────────────────────────────────
    # ДЕМО 1: Plan-and-Execute та Agentic RAG (Завдання 1 & 3)
    # ─────────────────────────────────────────────────────────────
    print_banner("1. ДЕМОНСТРАЦІЯ Plan-and-Execute та Agentic RAG")
    thread_rag = "demo-session-rag-001"
    config_rag = {"configurable": {"thread_id": thread_rag}}

    query_rag = "Поясни правило розподілу бюджету 50/30/20 та перевір мої ліміти за жовтень 2026"
    print(f"Користувач: {query_rag}")

    graph.invoke(
        {"messages": [HumanMessage(content=query_rag)]},
        config=config_rag,
    )

    state_rag = graph.get_state(config_rag)
    print("\nСформований план:")
    for idx, st in enumerate(state_rag.values.get("plan", []), 1):
        print(f"  {idx}. {st}")
    print("\nРезультати виконання кроків:")
    for res_step in state_rag.values.get("results", []):
        print(f"  * {res_step}")

    # ─────────────────────────────────────────────────────────────
    # ДЕМО 2: Persistence та відновлення стану (Завдання 2)
    # ─────────────────────────────────────────────────────────────
    print_banner("2. ДЕМОНСТРАЦІЯ Checkpointer (SqliteSaver) та відновлення стану")
    print(f"-> Файл бази даних: {db_path}")

    persistence_thread = "demo-session-persistence-001"
    persistence_config = {"configurable": {"thread_id": persistence_thread}}
    persistence_query = "Покажи підсумок витрат за жовтень"

    if is_live:
        persistence_planner = planner_llm
        persistence_executor = executor_llm
        persistence_replanner = replanner_llm
    else:
        persistence_planner = MockPlanner(
            [
                "1. Отримати транзакції за жовтень через query_transactions",
                "2. Підсумувати витрати через summarize_spending",
            ]
        )
        persistence_executor = DemoScenarioExecutor(
            [
                _demo_tool_response(
                    "Отримую транзакції за жовтень",
                    "query_transactions",
                    {"start_date": "2026-10-01", "end_date": "2026-10-31"},
                    "persistence-1",
                ),
                _demo_tool_response(
                    "Підсумовую збережені транзакції",
                    "summarize_spending",
                    {"start_date": "2026-10-01", "end_date": "2026-10-31"},
                    "persistence-2",
                ),
            ]
        )
        persistence_replanner = DemoReplanner(
            [
                ReplanDecision(
                    action="continue",
                    reasoning="Транзакції отримано, виконуємо підсумок.",
                )
            ]
        )

    # Фаза A: перший процес зупиняється після executor, але до replanner.
    saver_phase_a = get_sqlite_saver(db_path)
    graph_phase_a = create_plan_and_execute_graph(
        planner_llm=persistence_planner,
        executor_llm_with_tools=persistence_executor,
        replanner_llm=persistence_replanner,
        checkpointer=saver_phase_a,
        interrupt_after=["executor"],
    )
    graph_phase_a.invoke(
        {"messages": [HumanMessage(content=persistence_query)]},
        config=persistence_config,
    )
    paused_state = graph_phase_a.get_state(persistence_config)
    print(f"Фаза A: сесію '{persistence_thread}' призупинено після першого кроку:")
    print(f"  - Поточний крок: {paused_state.values.get('current_step')}")
    print(f"  - План: {paused_state.values.get('plan')}")
    print(f"  - Накопичені результати: {paused_state.values.get('results')}")
    print(f"  - Статус завершення: {paused_state.values.get('completed')}")
    saver_phase_a.conn.close()

    # Фаза B: новий процес відкриває той самий файл і продовжує thread_id.
    if is_live:
        persistence_planner = planner_llm
        persistence_executor = executor_llm
        persistence_replanner = replanner_llm
    else:
        persistence_planner = MockPlanner(
            [
                "1. Отримати транзакції за жовтень через query_transactions",
                "2. Підсумувати витрати через summarize_spending",
            ]
        )
        persistence_executor = DemoScenarioExecutor(
            [
                _demo_tool_response(
                    "Отримую транзакції за жовтень",
                    "query_transactions",
                    {"start_date": "2026-10-01", "end_date": "2026-10-31"},
                    "persistence-1",
                ),
                _demo_tool_response(
                    "Підсумовую збережені транзакції",
                    "summarize_spending",
                    {"start_date": "2026-10-01", "end_date": "2026-10-31"},
                    "persistence-2",
                ),
            ]
        )
        persistence_replanner = DemoReplanner(
            [
                ReplanDecision(
                    action="continue",
                    reasoning="Відновлюємо план після перезапуску процесу.",
                )
            ]
        )

    saver_phase_b = get_sqlite_saver(db_path)
    persistence_graph = create_plan_and_execute_graph(
        planner_llm=persistence_planner,
        executor_llm_with_tools=persistence_executor,
        replanner_llm=persistence_replanner,
        checkpointer=saver_phase_b,
    )
    restored_state = persistence_graph.get_state(persistence_config)
    print(f"Фаза B: відновлено з thread_id '{persistence_thread}' після restart:")
    print(f"  - Відновлений поточний крок: {restored_state.values.get('current_step')}")
    print(f"  - Відновлений план: {restored_state.values.get('plan')}")
    print(f"  - Попередні результати: {restored_state.values.get('results')}")
    resumed_result = persistence_graph.invoke(None, config=persistence_config)
    print("  - Продовження завершено:")
    print(f"    - Поточний крок: {resumed_result.get('current_step')}")
    print(f"    - Статус завершення: {resumed_result.get('completed')}")

    config_other = {"configurable": {"thread_id": "demo-session-isolated-002"}}
    state_other = persistence_graph.get_state(config_other)
    print(f"Перевірка ізоляції сесії 'demo-session-isolated-002':")
    print(f"  - Стан порожній (незалежний): {not bool(state_other.values)}")

    # ─────────────────────────────────────────────────────────────
    # ДЕМО 3: HITL — Сценарій APPROVE (Завдання 4)
    # ─────────────────────────────────────────────────────────────
    print_banner("3. ДЕМОНСТРАЦІЯ HITL (Human-in-the-Loop) — Сценарій APPROVE")
    thread_hitl_app = "demo-session-hitl-approve"
    config_hitl_app = {"configurable": {"thread_id": thread_hitl_app}}

    # Для HITL викликаємо операцію переказу
    query_hitl_app = "Заощадь 1500 грн у скарбничку залишку за жовтень через інструмент transfer_to_savings"
    print(f"Користувач: {query_hitl_app}")

    hitl_approve_graph = graph
    if not is_live:
        hitl_approve_graph = create_plan_and_execute_graph(
            planner_llm=MockPlanner(
                [
                    "Переказати 1500 грн у скарбничку через transfer_to_savings",
                    "Зафіксувати результат переказу",
                ]
            ),
            executor_llm_with_tools=DemoScenarioExecutor(
                [
                    _demo_tool_response(
                        "Ініціюю переказ у скарбничку",
                        "transfer_to_savings",
                        {
                            "amount": 1500.0,
                            "destination_account": "Скарбничка 'Подушка безпеки'",
                            "reason": "Заощадження залишку бюджету за жовтень",
                        },
                        "approve-1",
                    )
                ]
            ),
            replanner_llm=DemoReplanner([]),
            checkpointer=get_sqlite_saver(db_path),
        )

    hitl_approve_graph.invoke(
        {"messages": [HumanMessage(content=query_hitl_app)]},
        config=config_hitl_app,
    )

    state_hitl_app = hitl_approve_graph.get_state(config_hitl_app)
    if state_hitl_app.next == ("risky_action",) and state_hitl_app.values.get(
        "pending_risk"
    ):
        inter = state_hitl_app.values["pending_risk"]
        print("\n[INTERRUPT_BEFORE risky_action]")
        print(f"Дія: {inter.get('action')}")
        print(f"Параметри: {inter.get('args')}")
        print(f"Повідомлення: {inter.get('message')}")

        print("\n-> Оператор натискає: СХВАЛИТИ (decision = approve)")
        res_after = hitl_approve_graph.invoke(
            Command(resume={"decision": "approve"}),
            config=config_hitl_app,
        )
        print("Результат після відновлення (Resume):")
        for r in res_after.get("results", []):
            print(f"  * {r}")
        print(f"  - Статус завершення: {res_after.get('completed')}")
    else:
        print("Виконано без перехоплення.")

    # ─────────────────────────────────────────────────────────────
    # ДЕМО 4: HITL — Сценарій REJECT (Завдання 4)
    # ─────────────────────────────────────────────────────────────
    print_banner("4. ДЕМОНСТРАЦІЯ HITL (Human-in-the-Loop) — Сценарій REJECT")
    thread_hitl_rej = "demo-session-hitl-reject"
    config_hitl_rej = {"configurable": {"thread_id": thread_hitl_rej}}

    query_hitl_rej = "Перекажи 10000 грн на новий накопичувальний рахунок через transfer_to_savings"
    print(f"Користувач: {query_hitl_rej}")

    hitl_reject_graph = graph
    if not is_live:
        hitl_reject_graph = create_plan_and_execute_graph(
            planner_llm=MockPlanner(
                [
                    "Переказати 10000 грн у новий накопичувальний рахунок через transfer_to_savings",
                    "Зафіксувати результат відмови",
                ]
            ),
            executor_llm_with_tools=DemoScenarioExecutor(
                [
                    _demo_tool_response(
                        "Ініціюю переказ у новий накопичувальний рахунок",
                        "transfer_to_savings",
                        {
                            "amount": 10000.0,
                            "destination_account": "Новий накопичувальний рахунок",
                            "reason": "Формування резерву",
                        },
                        "reject-1",
                    )
                ]
            ),
            replanner_llm=DemoReplanner([]),
            checkpointer=get_sqlite_saver(db_path),
        )

    hitl_reject_graph.invoke(
        {"messages": [HumanMessage(content=query_hitl_rej)]},
        config=config_hitl_rej,
    )

    state_hitl_rej = hitl_reject_graph.get_state(config_hitl_rej)
    if state_hitl_rej.next == ("risky_action",) and state_hitl_rej.values.get(
        "pending_risk"
    ):
        inter = state_hitl_rej.values["pending_risk"]
        print("\n[INTERRUPT_BEFORE risky_action]")
        print(f"Дія: {inter.get('action')}")
        print(f"Параметри: {inter.get('args')}")

        print(
            "\n-> Оператор натискає: ВІДХИЛИТИ "
            "(decision = reject, причина: 'Сума перевищує вільний залишок')"
        )
        res_after_rej = hitl_reject_graph.invoke(
            Command(
                resume={
                    "decision": "reject",
                    "reason": "Сума перевищує вільний залишок",
                }
            ),
            config=config_hitl_rej,
        )
        print("Результат після відновлення (Resume):")
        for r in res_after_rej.get("results", []):
            print(f"  * {r}")
        print(f"  - Статус завершення: {res_after_rej.get('completed')}")

    # ─────────────────────────────────────────────────────────────
    # ДЕМО 5: HITL — Сценарій EDIT (Завдання 4)
    # ─────────────────────────────────────────────────────────────
    print_banner("5. ДЕМОНСТРАЦІЯ HITL (Human-in-the-Loop) — Сценарій EDIT")
    thread_hitl_edit = "demo-session-hitl-edit"
    config_hitl_edit = {"configurable": {"thread_id": thread_hitl_edit}}

    query_hitl_edit = (
        "Підготуй переказ 3000 грн у скарбничку, але дозволь оператору "
        "скоригувати параметри"
    )
    print(f"Користувач: {query_hitl_edit}")

    hitl_edit_graph = graph
    if not is_live:
        hitl_edit_graph = create_plan_and_execute_graph(
            planner_llm=MockPlanner(
                [
                    "Підготувати переказ 3000 грн через transfer_to_savings",
                    "Зафіксувати відредагований результат",
                ]
            ),
            executor_llm_with_tools=DemoScenarioExecutor(
                [
                    _demo_tool_response(
                        "Ініціюю переказ із параметрами для редагування",
                        "transfer_to_savings",
                        {
                            "amount": 3000.0,
                            "destination_account": "Скарбничка",
                            "reason": "Початкове заощадження",
                        },
                        "edit-1",
                    )
                ]
            ),
            replanner_llm=DemoReplanner([]),
            checkpointer=get_sqlite_saver(db_path),
        )

    hitl_edit_graph.invoke(
        {"messages": [HumanMessage(content=query_hitl_edit)]},
        config=config_hitl_edit,
    )
    state_hitl_edit = hitl_edit_graph.get_state(config_hitl_edit)
    if state_hitl_edit.next == ("risky_action",) and state_hitl_edit.values.get(
        "pending_risk"
    ):
        inter = state_hitl_edit.values["pending_risk"]
        print("\n[INTERRUPT_BEFORE risky_action]")
        print(f"Дія: {inter.get('action')}")
        print(f"Початкові параметри: {inter.get('args')}")

        edited_args = {
            "amount": 1000.0,
            "destination_account": "Резервний фонд",
            "reason": "Скориговане заощадження",
        }
        print(f"\n-> Оператор натискає: РЕДАГУВАТИ (decision = edit): {edited_args}")
        res_after_edit = hitl_edit_graph.invoke(
            Command(resume={"decision": "edit", "args": edited_args}),
            config=config_hitl_edit,
        )
        print("Результат після відновлення (Resume):")
        for r in res_after_edit.get("results", []):
            print(f"  * {r}")
        print(f"  - Статус завершення: {res_after_edit.get('completed')}")

    print_banner("ДЕМОНСТРАЦІЯ УСПІШНО ЗАВЕРШЕНА!")
    print(f"Файл SQLite збережено: {db_path} ({Path(db_path).stat().st_size} байт)")


if __name__ == "__main__":
    run_demonstrations()
