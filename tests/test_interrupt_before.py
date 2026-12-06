import json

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


class Planner:
    def invoke(self, _prompt):
        return Plan(goal="Переказ коштів", steps=["Зробити безпечну перевірку", "Переказати залишок"])


class Replanner:
    def invoke(self, _prompt):
        return ReplanDecision(action="finish", reasoning="Ціль досягнуто")


class Executor:
    def __init__(self):
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        if any(getattr(message, "type", "") == "tool" for message in messages):
            return AIMessage(content="Крок завершено")
        return AIMessage(
            content="Викликаю переказ коштів",
            tool_calls=[
                {
                    "name": "transfer_to_savings",
                    "args": {
                        "amount": 300.0,
                        "destination_account": "Скарбничка",
                        "reason": "Резерв",
                    },
                    "id": "risk-1",
                }
            ],
        )


def make_transfer(calls):
    def transfer(amount, destination_account, reason):
        calls.append(
            {
                "amount": amount,
                "destination_account": destination_account,
                "reason": reason,
            }
        )
        return json.dumps({"status": "success", "amount": amount})

    return StructuredTool.from_function(
        transfer,
        name="transfer_to_savings",
        description="Переказ коштів",
        args_schema=TransferToSavingsInput,
    )


def make_graph(tmp_path, executor, calls):
    return create_plan_and_execute_graph(
        planner_llm=Planner(),
        executor_llm_with_tools=executor,
        replanner_llm=Replanner(),
        tools=[make_transfer(calls)],
        checkpointer=get_sqlite_saver(str(tmp_path / "interrupt.db")),
    )


def test_risky_action_pauses_before_node_and_checkpoint_contains_request(tmp_path):
    calls = []
    graph = make_graph(tmp_path, Executor(), calls)
    config = {"configurable": {"thread_id": "interrupt-before"}}

    graph.invoke({"messages": [HumanMessage(content="Зроби переказ")]}, config=config)

    state = graph.get_state(config)
    assert state.next == ("risky_action",)
    assert state.values["pending_risk"] == {
        "name": "transfer_to_savings",
        "args": {
            "amount": 300.0,
            "destination_account": "Скарбничка",
            "reason": "Резерв",
        },
        "call_id": "risk-1",
    }
    assert calls == []


def test_resume_approve_runs_once_and_completes_step(tmp_path):
    calls = []
    graph = make_graph(tmp_path, Executor(), calls)
    config = {"configurable": {"thread_id": "approve"}}

    graph.invoke({"messages": [HumanMessage(content="Зроби переказ")]}, config=config)
    result = graph.invoke(Command(resume={"decision": "approve"}), config=config)

    assert result["completed"] is True
    assert result["current_step"] == 1
    assert calls == [
        {
            "amount": 300.0,
            "destination_account": "Скарбничка",
            "reason": "Резерв",
        }
    ]


def test_resume_reject_records_reason_without_invoking_tool(tmp_path):
    calls = []
    graph = make_graph(tmp_path, Executor(), calls)
    config = {"configurable": {"thread_id": "reject"}}

    graph.invoke({"messages": [HumanMessage(content="Зроби переказ")]}, config=config)
    result = graph.invoke(
        Command(resume={"decision": "reject", "reason": "Не зараз"}),
        config=config,
    )

    assert result["completed"] is True
    assert calls == []
    assert any("Не зараз" in item and "ВІДХИЛЕНО" in item for item in result["results"])


def test_resume_edit_executes_only_validated_replacement_args(tmp_path):
    calls = []
    graph = make_graph(tmp_path, Executor(), calls)
    config = {"configurable": {"thread_id": "edit"}}

    graph.invoke({"messages": [HumanMessage(content="Зроби переказ")]}, config=config)
    graph.invoke(
        Command(
            resume={
                "decision": "edit",
                "args": {
                    "amount": 100.0,
                    "destination_account": "Резерв",
                    "reason": "Скоригований резерв",
                },
            }
        ),
        config=config,
    )

    assert calls == [
        {
            "amount": 100.0,
            "destination_account": "Резерв",
            "reason": "Скоригований резерв",
        }
    ]


def test_safe_calls_before_risk_are_checkpointed_and_not_repeated(tmp_path):
    safe_calls = []
    transfer_calls = []

    def safe_lookup():
        safe_calls.append("safe")
        return "safe result"

    safe_tool = StructuredTool.from_function(
        safe_lookup,
        name="safe_lookup",
        description="Безпечна перевірка",
    )

    class MixedExecutor:
        def invoke(self, messages):
            tool_messages = [
                message for message in messages if getattr(message, "type", "") == "tool"
            ]
            if len(tool_messages) == 0:
                return AIMessage(
                    content="Перевіряю",
                    tool_calls=[
                        {
                            "name": "safe_lookup",
                            "args": {},
                            "id": "safe-1",
                        }
                    ],
                )
            if len(tool_messages) == 1:
                return AIMessage(
                    content="Тепер переказую",
                    tool_calls=[
                        {
                            "name": "transfer_to_savings",
                            "args": {
                                "amount": 300.0,
                                "destination_account": "Скарбничка",
                                "reason": "Резерв",
                            },
                            "id": "risk-1",
                        }
                    ],
                )
            return AIMessage(content="Готово")

    graph = create_plan_and_execute_graph(
        planner_llm=Planner(),
        executor_llm_with_tools=MixedExecutor(),
        replanner_llm=Replanner(),
        tools=[safe_tool, make_transfer(transfer_calls)],
        checkpointer=get_sqlite_saver(str(tmp_path / "mixed.db")),
    )
    config = {"configurable": {"thread_id": "mixed"}}

    graph.invoke({"messages": [HumanMessage(content="Зроби переказ")]}, config=config)
    checkpoint = graph.get_state(config)
    assert checkpoint.next == ("risky_action",)
    assert safe_calls == ["safe"]
    assert any("safe result" in output for output in checkpoint.values["step_tool_outputs"])

    graph.invoke(Command(resume={"decision": "approve"}), config=config)

    assert safe_calls == ["safe"]
    assert len(transfer_calls) == 1


def test_repeated_risky_calls_across_resumes_reach_loop_detection(tmp_path):
    transfer_calls = []

    class RepeatingRiskExecutor:
        def invoke(self, _messages):
            return AIMessage(
                content="Повторюю переказ",
                tool_calls=[
                    {
                        "name": "transfer_to_savings",
                        "args": {
                            "amount": 300.0,
                            "destination_account": "Скарбничка",
                            "reason": "Резерв",
                        },
                        "id": "same-risk",
                    }
                ],
            )

    graph = create_plan_and_execute_graph(
        planner_llm=Planner(),
        executor_llm_with_tools=RepeatingRiskExecutor(),
        replanner_llm=Replanner(),
        tools=[make_transfer(transfer_calls)],
        checkpointer=get_sqlite_saver(str(tmp_path / "repeated-risk.db")),
    )
    config = {"configurable": {"thread_id": "repeated-risk"}}

    graph.invoke({"messages": [HumanMessage(content="Зроби переказ")]}, config=config)
    assert graph.get_state(config).values["step_repeat_count"] == 1

    graph.invoke(Command(resume={"decision": "approve"}), config=config)
    assert graph.get_state(config).values["step_repeat_count"] == 2

    result = graph.invoke(Command(resume={"decision": "approve"}), config=config)

    assert result["completed"] is True
    assert any("loop_detected" in item for item in result["results"])
    assert len(transfer_calls) == 2
    assert graph.get_state(config).values["step_repeat_count"] == 3
