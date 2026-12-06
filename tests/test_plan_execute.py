import chromadb
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import ValidationError

from agent import REACT_TOOLS
from knowledge import init_knowledge_base, search_knowledge
from plan_execute import (
    ALL_AGENT_TOOLS,
    MAX_PROMPT_CONTEXT_CHARS,
    MAX_PROMPT_CONTEXT_RESULTS,
    Plan,
    ReplanDecision,
    create_plan_and_execute_graph,
    make_executor_node,
    make_replanner_node,
    should_end,
)
from tools import check_budget_status


def prompt_text(prompt):
    if isinstance(prompt, str):
        return prompt
    return "\n".join(str(getattr(message, "content", message)) for message in prompt)


def test_plan_execute_and_react_use_distinct_tool_registries():
    plan_tools = {tool.name for tool in ALL_AGENT_TOOLS}
    react_tools = {tool.name for tool in REACT_TOOLS}

    assert {"search_knowledge", "transfer_to_savings"} <= plan_tools
    assert "transfer_to_savings" not in react_tools


def test_plan_pydantic_model():
    p = Plan(goal="Аналіз бюджету", steps=["Крок 1", "Крок 2"])
    assert p.goal == "Аналіз бюджету"
    assert len(p.steps) == 2


@pytest.mark.parametrize(
    "steps",
    [
        ["Один крок"],
        ["Крок 1", "Крок 2", "Крок 3", "Крок 4", "Крок 5", "Крок 6"],
    ],
)
def test_plan_requires_two_to_five_steps(steps):
    with pytest.raises(ValidationError):
        Plan(goal="Аналіз бюджету", steps=steps)


def test_replan_decision_pydantic_model():
    d1 = ReplanDecision(action="continue", reasoning="Продовжуємо за планом")
    assert d1.action == "continue"
    assert d1.updated_steps is None

    d2 = ReplanDecision(
        action="replan",
        updated_steps=["Новий крок 1"],
        reasoning="Переплановано через нові обставини",
    )
    assert d2.action == "replan"
    assert d2.updated_steps == ["Новий крок 1"]

    d3 = ReplanDecision(action="finish", reasoning="Ціль досягнуто")
    assert d3.action == "finish"


def test_replan_action_requires_updated_steps():
    with pytest.raises(ValidationError, match="updated_steps"):
        ReplanDecision(action="replan", reasoning="Потрібно змінити план")


def test_should_end_condition():
    assert should_end({"completed": True}) == "__end__"
    assert should_end({"completed": False}) == "executor"
    assert should_end({}) == "executor"


class RecordingPlanner:
    def __init__(self, events, steps):
        self.events = events
        self.steps = steps

    def invoke(self, prompt):
        self.events.append(("planner", prompt))
        return Plan(goal="Перевірити бюджет", steps=self.steps)


class RecordingExecutor:
    def __init__(self, events):
        self.events = events
        self.steps = []

    def invoke(self, prompt):
        prompt = prompt_text(prompt)
        self.events.append(("executor", prompt))
        marker = "Поточний крок ("
        start = prompt.index(marker) + len(marker)
        self.steps.append(int(prompt[start : prompt.index("/", start)]))
        return AIMessage(content="Крок виконано")


class SequenceReplanner:
    def __init__(self, events, decisions):
        self.events = events
        self.decisions = iter(decisions)

    def invoke(self, prompt):
        self.events.append(("replanner", prompt))
        return next(self.decisions)


def build_test_graph(events, steps, decisions, executor=None):
    executor = executor or RecordingExecutor(events)
    graph = create_plan_and_execute_graph(
        planner_llm=RecordingPlanner(events, steps),
        executor_llm_with_tools=executor,
        replanner_llm=SequenceReplanner(events, decisions),
    )
    return graph, executor


def test_plan_execute_runs_nodes_in_order_and_accumulates_results():
    events = []
    steps = ["Отримати дані", "Перевірити ліміти", "Сформувати висновок"]
    graph, executor = build_test_graph(
        events,
        steps,
        [
            ReplanDecision(action="continue", reasoning="План актуальний"),
            ReplanDecision(action="continue", reasoning="План актуальний"),
            ReplanDecision(action="finish", reasoning="Ціль досягнуто"),
        ],
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="Перевір бюджет")]},
        config={"configurable": {"thread_id": "flow"}},
    )

    assert [event[0] for event in events] == [
        "planner",
        "executor",
        "replanner",
        "executor",
        "replanner",
        "executor",
    ]
    assert result["goal"] == "Перевірити бюджет"
    assert result["plan"] == steps
    assert executor.steps == [1, 2, 3]
    assert result["current_step"] == 3
    assert len(result["results"]) == 3
    assert result["completed"] is True


def test_continue_keeps_plan_and_moves_to_next_step():
    events = []
    steps = ["Перший крок", "Другий крок"]
    graph, executor = build_test_graph(
        events,
        steps,
        [
            ReplanDecision(action="continue", reasoning="Потрібен наступний крок"),
            ReplanDecision(action="finish", reasoning="Достатньо результатів"),
        ],
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="Виконай план")]},
        config={"configurable": {"thread_id": "continue"}},
    )

    assert result["plan"] == steps
    assert result["current_step"] == 2
    assert executor.steps == [1, 2]
    assert len(result["results"]) == 2


def test_replan_replaces_only_remaining_steps():
    events = []
    original_steps = ["Перший крок", "Застарілий крок", "Ще один крок"]
    graph, executor = build_test_graph(
        events,
        original_steps,
        [
            ReplanDecision(
                action="replan",
                updated_steps=["Актуальний крок", "Фінальний крок"],
                reasoning="Проміжний результат змінив план",
            ),
            ReplanDecision(action="continue", reasoning="Продовжуємо оновлений план"),
            ReplanDecision(action="finish", reasoning="Ціль досягнуто"),
        ],
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="Виконай план")]},
        config={"configurable": {"thread_id": "replan"}},
    )

    assert result["plan"] == [
        "Перший крок",
        "Актуальний крок",
        "Фінальний крок",
    ]
    assert result["current_step"] == 3
    assert executor.steps == [1, 2, 3]
    assert len(result["results"]) == 3
    assert "Перший крок" in result["results"][0]
    assert "Актуальний крок" in result["results"][1]
    assert "Фінальний крок" in result["results"][2]
    assert "Застарілий крок" not in "\n".join(result["results"])


def test_graph_finishes_automatically_after_all_steps():
    events = []
    graph, executor = build_test_graph(
        events,
        ["Перший крок", "Другий крок"],
        [
            ReplanDecision(action="continue", reasoning="Виконуємо другий крок"),
            ReplanDecision(action="continue", reasoning="План завершено"),
        ],
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="Виконай усе")]},
        config={"configurable": {"thread_id": "automatic-finish"}},
    )

    assert result["completed"] is True
    assert result["current_step"] == 2
    assert len(result["results"]) == 2
    assert executor.steps == [1, 2]


def test_replanner_node_runs_after_final_executor():
    events = []
    graph, _ = build_test_graph(
        events,
        ["Перший крок", "Другий крок"],
        [ReplanDecision(action="continue", reasoning="Виконуємо другий крок")],
    )

    updates = list(
        graph.stream(
            {"messages": [HumanMessage(content="Виконай усе")]},
            config={"configurable": {"thread_id": "final-replanner"}},
            stream_mode="updates",
        )
    )

    assert [next(iter(update)) for update in updates] == [
        "planner",
        "executor",
        "replanner",
        "executor",
        "replanner",
    ]


def test_finish_can_stop_before_remaining_steps():
    events = []
    graph, executor = build_test_graph(
        events,
        ["Перший крок", "Непотрібний крок"],
        [ReplanDecision(action="finish", reasoning="Ціль уже досягнута")],
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="Виконай достатній мінімум")]},
        config={"configurable": {"thread_id": "early-finish"}},
    )

    assert result["completed"] is True
    assert result["current_step"] == 1
    assert len(result["results"]) == 1
    assert executor.steps == [1]


def test_executor_and_replanner_use_bounded_result_context():
    class PromptRecorder:
        def __init__(self, response):
            self.prompt = ""
            self.response = response

        def invoke(self, prompt):
            self.prompt = prompt_text(prompt)
            return self.response

    results = [
        f"result-{index}-" + ("x" * MAX_PROMPT_CONTEXT_CHARS)
        for index in range(MAX_PROMPT_CONTEXT_RESULTS + 2)
    ]
    state = {
        "plan": ["Поточний крок"],
        "current_step": 0,
        "results": results,
    }

    executor = PromptRecorder(AIMessage(content="Готово"))
    make_executor_node(executor, {})(state)
    assert "result-0-" not in executor.prompt
    assert f"result-{len(results) - 1}-" in executor.prompt
    assert len(executor.prompt) < MAX_PROMPT_CONTEXT_CHARS + 1000

    replanner = PromptRecorder(
        ReplanDecision(action="finish", reasoning="Достатньо результатів")
    )
    make_replanner_node(replanner)(state)
    assert "result-0-" not in replanner.prompt
    assert f"result-{len(results) - 1}-" in replanner.prompt
    assert len(replanner.prompt) < MAX_PROMPT_CONTEXT_CHARS + 1000


class AgenticSelectionExecutor:
    def __init__(self):
        self.tool_calls = []

    def invoke(self, prompt):
        has_tool_result = not isinstance(prompt, str) and any(
            getattr(message, "type", "") == "tool" for message in prompt
        )
        prompt = prompt_text(prompt)
        if has_tool_result:
            return AIMessage(content="Готово")
        if not self.tool_calls:
            tool_name = "search_knowledge"
            args = {
                "query": "Поясни правило бюджетування 50/30/20",
            }
        else:
            tool_name = "check_budget_status"
            args = {"month": "2026-10"}

        self.tool_calls.append(tool_name)
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": tool_name,
                    "args": args,
                    "id": f"call-{len(self.tool_calls)}",
                    "type": "tool_call",
                }
            ],
        )


def test_agentic_executor_selects_rag_only_for_information_step(tmp_path):
    init_knowledge_base(
        client=chromadb.PersistentClient(path=str(tmp_path))
    )
    executor = AgenticSelectionExecutor()
    graph = create_plan_and_execute_graph(
        planner_llm=RecordingPlanner(
            [],
            ["Інформаційне правило 50/30/20", "Аналітична перевірка лімітів"],
        ),
        executor_llm_with_tools=executor,
        replanner_llm=SequenceReplanner(
            [],
            [
                ReplanDecision(action="continue", reasoning="Потрібен аналіз"),
                ReplanDecision(action="finish", reasoning="Обидва кроки виконані"),
            ],
        ),
        tools=[search_knowledge, check_budget_status],
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="Поясни правило і перевір ліміти")]},
        config={"configurable": {"thread_id": "agentic-rag-selection"}},
    )

    assert executor.tool_calls == ["search_knowledge", "check_budget_status"]
    assert result["current_step"] == 2
    assert len(result["results"]) == 2
    assert "50/30/20" in result["results"][0]
    assert "search_knowledge" in result["results"][0]
    assert "check_budget_status" in result["results"][1]
