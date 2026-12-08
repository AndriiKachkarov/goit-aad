import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import StructuredTool
from langgraph.types import Command

from plan_execute import (
    Plan,
    ReplanDecision,
    create_plan_and_execute_graph,
    get_sqlite_saver,
)
from tools import TransferToSavingsInput


class MockPlannerHITL:
    def invoke(self, _prompt):
        return Plan(
            goal="Переказ коштів",
            steps=[
                "Переказати 3000 грн у скарбничку",
                "Підтвердити результат операції",
            ],
        )

class MockExecutorWithRiskyCall:
    def invoke(self, _prompt):
        if any(getattr(message, "type", "") == "tool" for message in _prompt):
            return AIMessage(content="Операцію оброблено")
        msg = AIMessage(content="Викликаю переказ коштів")
        msg.tool_calls = [
            {
                "name": "transfer_to_savings",
                "args": {
                    "amount": 3000.0,
                    "destination_account": "Скарбничка",
                    "reason": "Заощадження залишку",
                },
                "id": "call_1",
            }
        ]
        return msg

class MockReplannerHITL:
    def invoke(self, _prompt):
        return ReplanDecision(action="finish", reasoning="Операцію завершено")


def make_spy_transfer(calls: list[dict]) -> StructuredTool:
    def spy_transfer(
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
        return json.dumps({"status": "success", "amount": amount})

    return StructuredTool.from_function(
        func=spy_transfer,
        name="transfer_to_savings",
        description="Тестовий переказ коштів",
        args_schema=TransferToSavingsInput,
    )


def make_hitl_graph(tmp_path, tools=None):
    return create_plan_and_execute_graph(
        planner_llm=MockPlannerHITL(),
        executor_llm_with_tools=MockExecutorWithRiskyCall(),
        replanner_llm=MockReplannerHITL(),
        tools=tools,
        checkpointer=get_sqlite_saver(str(tmp_path)),
    )


def test_hitl_approve_scenario(tmp_path):
    db_file = tmp_path / "hitl_approve.db"
    graph = make_hitl_graph(db_file)
    config = {"configurable": {"thread_id": "thread_approve"}}

    # Запуск 1: має зупинитися на interrupt
    graph.invoke(
        {"messages": [HumanMessage(content="Перекажи залишок")]},
        config=config,
    )
    state = graph.get_state(config)
    assert state.next == ("risky_action",)
    interrupt_info = state.values["pending_risk"]
    assert interrupt_info["name"] == "transfer_to_savings"
    assert interrupt_info["args"]["amount"] == 3000.0

    # Resume зі схваленням (canonical HITL payload)
    res_after = graph.invoke(
        Command(resume={"decision": "approve"}),
        config=config,
    )
    assert graph.get_state(config).config["configurable"]["thread_id"] == "thread_approve"
    assert res_after["completed"] is True
    assert any(
        "decision=approve" in r and "success" in r and "3000" in r
        for r in res_after["results"]
    )


def test_hitl_reject_scenario(tmp_path):
    db_file = tmp_path / "hitl_reject.db"
    calls: list[dict] = []
    graph = make_hitl_graph(db_file, tools=[make_spy_transfer(calls)])
    config = {"configurable": {"thread_id": "thread_reject"}}

    # Запуск: зупинка перед risky_action
    graph.invoke(
        {"messages": [HumanMessage(content="Перекажи кошти")]},
        config=config,
    )
    state = graph.get_state(config)
    assert state.next == ("risky_action",)

    # Resume з відхиленням (reject)
    res_after = graph.invoke(
        Command(
            resume={
                "decision": "reject",
                "reason": "Зависока сума для кінця місяця",
            }
        ),
        config=config,
    )
    assert graph.get_state(config).config["configurable"]["thread_id"] == "thread_reject"
    assert res_after["completed"] is True
    assert any("ВІДХИЛЕНО" in r for r in res_after["results"])
    assert any("Зависока сума" in r for r in res_after["results"])
    assert calls == []


def test_hitl_edit_executes_validated_changed_args(tmp_path):
    db_file = tmp_path / "hitl_edit.db"
    calls: list[dict] = []
    graph = make_hitl_graph(db_file, tools=[make_spy_transfer(calls)])
    config = {"configurable": {"thread_id": "thread_edit"}}

    graph.invoke(
        {"messages": [HumanMessage(content="Перекажи кошти з редагуванням")]},
        config=config,
    )
    assert graph.get_state(config).next == ("risky_action",)

    res_after = graph.invoke(
        Command(
            resume={
                "decision": "edit",
                "args": {
                    "amount": 1000.0,
                    "destination_account": "Резервний фонд",
                    "reason": "Скориговане заощадження",
                },
            }
        ),
        config=config,
    )
    assert graph.get_state(config).config["configurable"]["thread_id"] == "thread_edit"

    assert res_after["completed"] is True
    assert calls == [
        {
            "amount": 1000.0,
            "destination_account": "Резервний фонд",
            "reason": "Скориговане заощадження",
        }
    ]
    assert any(
        "decision=edit" in result
        and "1000.0" in result
        and "Резервний фонд" in result
        for result in res_after["results"]
    )


def test_hitl_edit_rejects_invalid_changed_args(tmp_path):
    db_file = tmp_path / "hitl_edit_invalid.db"
    calls: list[dict] = []
    graph = make_hitl_graph(db_file, tools=[make_spy_transfer(calls)])
    config = {"configurable": {"thread_id": "thread_edit_invalid"}}

    graph.invoke(
        {"messages": [HumanMessage(content="Перекажи кошти")]},
        config=config,
    )
    assert graph.get_state(config).next == ("risky_action",)

    with pytest.raises(ValueError, match="greater than 0|більше нуля"):
        graph.invoke(
            Command(
                resume={
                    "decision": "edit",
                    "args": {
                        "amount": -1,
                        "destination_account": "Резерв",
                        "reason": "Некоректна сума",
                    },
                }
            ),
            config=config,
        )

    assert calls == []
