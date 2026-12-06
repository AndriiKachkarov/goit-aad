from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import StructuredTool

from plan_execute import (
    Plan,
    ReplanDecision,
    create_plan_and_execute_graph,
    make_executor_node,
)
from tools import (
    TransferToSavingsInput,
    check_budget_status,
    query_transactions,
)


class SequencedExecutor:
    def __init__(self, responses: list[AIMessage]):
        self.responses = iter(responses)
        self.calls = 0

    def invoke(self, _messages):
        self.calls += 1
        return next(self.responses)


def _tool_call(name: str, args: dict, call_id: str) -> dict:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def _state() -> dict:
    return {
        "plan": ["Зібрати транзакції та перевірити ліміти"],
        "current_step": 0,
        "results": [],
        "messages": [HumanMessage(content="Проаналізуй бюджет")],
    }


def test_executor_runs_multiple_react_tool_iterations_for_one_plan_step():
    executor = SequencedExecutor(
        [
            AIMessage(
                content="",
                tool_calls=[
                    _tool_call(
                        "query_transactions",
                        {
                            "start_date": "2026-10-01",
                            "end_date": "2026-10-31",
                            "category": "Продукти",
                        },
                        "query-1",
                    )
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    _tool_call(
                        "check_budget_status",
                        {"month": "2026-10"},
                        "budget-1",
                    )
                ],
            ),
            AIMessage(content="Обидві перевірки завершено."),
        ]
    )

    result = make_executor_node(
        executor,
        {
            "query_transactions": query_transactions,
            "check_budget_status": check_budget_status,
        },
    )(_state())

    assert executor.calls == 3
    assert result["current_step"] == 1
    assert len(result["results"]) == 1
    assert "query_transactions" in result["results"][0]
    assert "check_budget_status" in result["results"][0]


def test_executor_propagates_react_guard_status():
    repeated_call = _tool_call(
        "query_transactions",
        {
            "start_date": "2026-10-01",
            "end_date": "2026-10-31",
            "category": "Продукти",
        },
        "repeat",
    )
    executor = SequencedExecutor(
        [
            AIMessage(content="", tool_calls=[repeated_call]),
            AIMessage(content="", tool_calls=[repeated_call]),
            AIMessage(content="", tool_calls=[repeated_call]),
        ]
    )

    class Planner:
        def invoke(self, _prompt):
            return Plan(
                goal="Перевірити бюджет",
                steps=["Повторити запит", "Завершити перевірку"],
            )

    class Replanner:
        def __init__(self):
            self.prompt = ""

        def invoke(self, prompt):
            self.prompt = prompt
            return ReplanDecision(action="finish", reasoning="Зупиняємося")

    replanner = Replanner()
    graph = create_plan_and_execute_graph(
        planner_llm=Planner(),
        executor_llm_with_tools=executor,
        replanner_llm=replanner,
        tools=[query_transactions],
    )
    result = graph.invoke(
        {"messages": [HumanMessage(content="Перевір бюджет")]},
        config={"configurable": {"thread_id": "guard"}},
    )

    assert result["current_step"] == 0
    assert "loop_detected" in result["results"][0]
    assert "loop_detected" in replanner.prompt
    assert result["pending_risk"] is None


def test_replan_rebuilds_react_context_for_updated_step():
    def broken_tool() -> str:
        raise RuntimeError("упавший tool")

    failed_tool = StructuredTool.from_function(
        broken_tool,
        name="broken_tool",
        description="A tool that fails for this regression test",
    )

    class Planner:
        def invoke(self, _prompt):
            return Plan(
                goal="Перевірити бюджет",
                steps=["Застарілий крок", "Невикористаний крок"],
            )

    class Executor:
        def __init__(self):
            self.messages = []
            self.calls = 0

        def invoke(self, messages):
            self.calls += 1
            self.messages.append(messages)
            if self.calls == 1:
                return AIMessage(
                    content="",
                    tool_calls=[_tool_call("broken_tool", {}, "broken-1")],
                )
            return AIMessage(content="Новий крок виконано")

    class Replanner:
        def invoke(self, _prompt):
            return ReplanDecision(
                action="replan",
                updated_steps=["Новий крок"],
                reasoning="Замінюємо крок після помилки",
            )

    executor = Executor()
    graph = create_plan_and_execute_graph(
        planner_llm=Planner(),
        executor_llm_with_tools=executor,
        replanner_llm=Replanner(),
        tools=[failed_tool],
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="Перевір бюджет")]},
        config={"configurable": {"thread_id": "replan-context"}},
    )

    assert result["completed"] is True
    assert result["current_step"] == 1
    assert executor.calls == 2
    assert any(
        "Поточний крок (1/1) Plan-and-Execute: Новий крок"
        in str(message.content)
        for message in executor.messages[1]
    )


def test_executor_does_not_execute_risky_call():
    executed: list[dict] = []
    transfer = StructuredTool.from_function(
        lambda amount, destination_account, reason: executed.append(
            {
                "amount": amount,
                "destination_account": destination_account,
                "reason": reason,
            }
        )
        or "transferred",
        name="transfer_to_savings",
        description="Transfer funds",
        args_schema=TransferToSavingsInput,
    )
    executor = SequencedExecutor(
        [
            AIMessage(
                content="",
                tool_calls=[
                    _tool_call(
                        "transfer_to_savings",
                        {
                            "amount": 100.0,
                            "destination_account": "Скарбничка",
                            "reason": "Резерв",
                        },
                        "risk-1",
                    )
                ],
            )
        ]
    )

    result = make_executor_node(
        executor,
        {"transfer_to_savings": transfer},
    )(_state())

    assert executed == []
    assert result["current_step"] == 0
    assert result["completed"] is False
    assert result["pending_risk"]["name"] == "transfer_to_savings"
    assert result["step_tool_outputs"] == []
