from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt
from pydantic import BaseModel, ConfigDict, Field, model_validator

from knowledge import search_knowledge
from tools import TOOLS

DEFAULT_DB_PATH = "agent_state.db"
MAX_PLAN_STEPS = 5
MAX_MESSAGE_HISTORY = 20
MAX_PROMPT_CONTEXT_RESULTS = 4
MAX_PROMPT_CONTEXT_CHARS = 6000

RISKY_TOOLS: set[str] = {"transfer_to_savings"}
ALL_AGENT_TOOLS: list[BaseTool] = [*TOOLS, search_knowledge]
TOOLS_BY_NAME: dict[str, BaseTool] = {t.name: t for t in ALL_AGENT_TOOLS}


# ── Structured Output Models ─────────────────────────────────────
class Plan(BaseModel):
    """План виконання задачі від користувача."""

    goal: str = Field(description="Головна ціль або формулювання задачі користувача.")
    steps: list[str] = Field(
        min_length=2,
        max_length=MAX_PLAN_STEPS,
        description="Послідовний список із 2-5 чітких виконуваних кроків для досягнення цілі.",
    )


class ReplanDecision(BaseModel):
    """Рішення вузла replanner: продовжити, перепланувати чи завершити."""

    action: Literal["continue", "replan", "finish"] = Field(
        description="continue = виконати наступний крок, replan = змінити список залишкових кроків, finish = завершити виконання."
    )
    updated_steps: list[str] | None = Field(
        default=None,
        max_length=MAX_PLAN_STEPS,
        description="Оновлений список наступних кроків (заповнюється лише якщо action='replan').",
    )
    reasoning: str = Field(
        description="Коротке пояснення причини прийнятого рішення українською мовою."
    )


class HITLDecision(BaseModel):
    """Нормалізоване рішення оператора для ризикової дії."""

    model_config = ConfigDict(extra="forbid")

    decision: Literal["approve", "reject", "edit"] = Field(
        description="approve = виконати, reject = відхилити, edit = змінити параметри і виконати."
    )
    reason: str | None = Field(
        default=None,
        description="Причина відмови або пояснення рішення оператора.",
    )
    args: dict[str, Any] | None = Field(
        default=None,
        description="Змінені аргументи ризикового tool для decision='edit'.",
    )

    @model_validator(mode="after")
    def validate_edit_args(self) -> HITLDecision:
        if self.decision == "edit" and self.args is None:
            raise ValueError("Для decision='edit' потрібно передати args")
        return self


def _format_results_context(results: list[str]) -> str:
    """Повертає обмежений контекст результатів для наступного LLM-виклику."""
    recent_results = results[-MAX_PROMPT_CONTEXT_RESULTS:]
    context = "\n".join(recent_results)
    if len(context) <= MAX_PROMPT_CONTEXT_CHARS:
        return context

    latest_result = recent_results[-1]
    if len(latest_result) >= MAX_PROMPT_CONTEXT_CHARS:
        return latest_result[:MAX_PROMPT_CONTEXT_CHARS]

    older_context = "\n".join(recent_results[:-1])
    remaining_chars = MAX_PROMPT_CONTEXT_CHARS - len(latest_result) - 1
    context = older_context[-remaining_chars:]
    return f"{context}\n{latest_result}"


def normalize_hitl_decision(value: Any) -> HITLDecision:
    """Перетворює resume payload на єдиний формат рішення HITL.

    Canonical API використовує ``decision``. Поле ``approved`` підтримується
    лише для backward compatibility зі старими збереженими thread-ами.
    """
    if isinstance(value, HITLDecision):
        return value
    if isinstance(value, bool):
        return HITLDecision(decision="approve" if value else "reject")
    if isinstance(value, Mapping):
        if "decision" in value:
            return HITLDecision.model_validate(dict(value))
        if "approved" in value:
            approved = value["approved"]
            if not isinstance(approved, bool):
                raise ValueError("Поле approved має бути boolean")
            return HITLDecision(
                decision="approve" if approved else "reject",
                reason=value.get("reason"),
            )
    raise ValueError(
        "Некоректне HITL-рішення: очікується "
        "{'decision': 'approve'|'reject'|'edit', ...}"
    )


def validate_tool_args(tool_fn: BaseTool, args: Mapping[str, Any]) -> dict[str, Any]:
    """Валідовує аргументи tool його Pydantic-схемою перед виконанням."""
    schema = tool_fn.args_schema
    if isinstance(schema, type) and issubclass(schema, BaseModel):
        validated = schema.model_validate(dict(args))
        return validated.model_dump(mode="python")
    raise TypeError(f"Tool '{tool_fn.name}' не має Pydantic args_schema")


# ── State Definition ─────────────────────────────────────────────
def add_bounded_messages(
    left: list[AnyMessage], right: list[AnyMessage]
) -> list[AnyMessage]:
    """Додає повідомлення та зберігає лише обмежене вікно історії."""
    return add_messages(left, right)[-MAX_MESSAGE_HISTORY:]


class PlanExecuteState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_bounded_messages]
    goal: str
    plan: list[str]
    current_step: int
    results: list[str]
    completed: bool


# ── Router ───────────────────────────────────────────────────────
def should_end(state: PlanExecuteState) -> Literal["executor", "__end__"]:
    if state.get("completed", False):
        return END
    return "executor"


# ── Node Factories ───────────────────────────────────────────────
def make_planner_node(planner_llm: Any):
    def planner_node(state: PlanExecuteState) -> dict[str, Any]:
        """Аналізує запит користувача та створює початковий план дій."""
        messages = state.get("messages", [])
        user_query = ""
        for m in reversed(messages):
            if isinstance(m, HumanMessage) or getattr(m, "type", "") == "human":
                user_query = str(m.content)
                break
            if isinstance(m, dict) and m.get("role") == "user":
                user_query = str(m.get("content", ""))
                break

        if not user_query and messages:
            user_query = str(getattr(messages[0], "content", messages[0]))

        prompt = (
            f"Користувач звернувся із запитом:\n\"{user_query}\"\n\n"
            "Склади послідовний, конкретний план досягнення цілі з 2-5 кроків.\n"
            "Враховуй доступні інструменти:\n"
            "- query_transactions (вибірка транзакцій за датами та категорією)\n"
            "- summarize_spending (підсумок витрат за категоріями)\n"
            "- compare_categories (порівняння двох категорій витрат)\n"
            "- check_budget_status (аудит перевищення місячних лімітів)\n"
            "- search_knowledge (пошук довідкових правил 50/30/20, фінансової подушки, кешбеку)\n"
            "- transfer_to_savings (переказ коштів у скарбничку/заощадження — ризикова дія)\n"
        )

        planner_response = planner_llm.invoke(prompt)
        plan = (
            planner_response
            if isinstance(planner_response, Plan)
            else Plan.model_validate(planner_response)
        )
        plan_steps = plan.steps
        goal_text = plan.goal

        return {
            "goal": goal_text,
            "plan": plan_steps,
            "current_step": 0,
            "results": [],
            "completed": False,
            "messages": [
                AIMessage(
                    content=f"Сформовано план для досягнення цілі '{goal_text}':\n"
                    + "\n".join(f"{i+1}. {step}" for i, step in enumerate(plan_steps))
                )
            ],
        }

    return planner_node


def make_executor_node(llm_with_tools: Any, tools_by_name: dict[str, BaseTool]):
    def executor_node(state: PlanExecuteState) -> dict[str, Any]:
        """Виконує поточний крок плану за допомогою LLM та інструментів."""
        step_idx = state.get("current_step", 0)
        plan = state.get("plan", [])
        results = state.get("results", [])

        if step_idx >= len(plan):
            return {"completed": True}

        current_step_text = plan[step_idx]
        results_context = _format_results_context(results)

        prompt = (
            f"Ти виконавець кроку у Plan-and-Execute агенті.\n"
            f"Поточний крок ({step_idx + 1}/{len(plan)}): {current_step_text}\n"
            f"Останні результати виконання:\n{results_context}\n"
            "Виконай цей крок. Якщо потрібен інструмент — виклич відповідний tool із точними параметрами."
        )

        response = llm_with_tools.invoke(prompt)
        tool_calls = getattr(response, "tool_calls", []) or []

        step_output = getattr(response, "content", "")
        if tool_calls:
            tool_outputs: list[str] = []
            for tc in tool_calls:
                tool_name = tc.get("name")
                tool_args = tc.get("args", {})

                # ── HITL Interrupt для ризикових інструментів ──
                if tool_name in RISKY_TOOLS:
                    approval = interrupt(
                        {
                            "action": tool_name,
                            "args": tool_args,
                            "message": (
                                f"УВАГА: Спроба виконання ризикової операції '{tool_name}'.\n"
                                f"Параметри: {tool_args}\n"
                                "Потрібне підтвердження оператора (approve/reject)."
                            ),
                        }
                    )
                    decision = normalize_hitl_decision(approval)
                    tool_fn = tools_by_name.get(tool_name)
                    if tool_fn is None:
                        raise KeyError(f"Ризиковий tool '{tool_name}' не зареєстрований")

                    if decision.decision == "reject":
                        reason = decision.reason or "Відхилено оператором"
                        tool_outputs.append(
                            f"{tool_name} [decision=reject, args={tool_args}]: "
                            f"Дію ВІДХИЛЕНО: {reason}"
                        )
                    else:
                        effective_args = tool_args
                        if decision.decision == "edit":
                            effective_args = validate_tool_args(
                                tool_fn, decision.args or {}
                            )
                        exec_res = tool_fn.invoke(effective_args)
                        tool_outputs.append(
                            f"{tool_name} [decision={decision.decision}, "
                            f"args={effective_args}]: {exec_res}"
                        )
                else:
                    tool_fn = tools_by_name.get(tool_name)
                    if tool_fn:
                        exec_res = tool_fn.invoke(tool_args)
                        tool_outputs.append(f"{tool_name}: {exec_res}")
                    else:
                        tool_outputs.append(f"Невідомий інструмент: {tool_name}")

            step_output = " | ".join(tool_outputs)

        new_results = [*results, f"Крок {step_idx + 1} ({current_step_text}): {step_output}"]
        return {
            "current_step": step_idx + 1,
            "results": new_results,
            "messages": [AIMessage(content=f"Виконано крок {step_idx + 1}: {step_output}")],
        }

    return executor_node


def make_replanner_node(replanner_llm: Any):
    def replanner_node(state: PlanExecuteState) -> dict[str, Any]:
        """Оцінює прогрес та вирішує: продовжувати, змінювати план чи завершити."""
        plan = state.get("plan", [])
        step_idx = state.get("current_step", 0)
        results = state.get("results", [])
        results_context = _format_results_context(results)

        if step_idx >= len(plan):
            return {
                "completed": True,
                "messages": [AIMessage(content="Усі кроки плану успішно виконані.")],
            }

        remaining_steps = plan[step_idx:]
        prompt = (
            "Оціни прогрес виконання задачі:\n"
            f"Початковий план: {plan}\n"
            f"Виконано кроків: {step_idx} з {len(plan)}\n"
            f"Останні результати:\n{results_context}\n"
            f"Залишилися кроки: {remaining_steps}\n\n"
            "Прийми рішення ReplanDecision:\n"
            "- action='continue' (якщо план актуальний і слід виконати наступний крок)\n"
            "- action='replan' (якщо проміжні результати вимагають скоригувати залишкові кроки, передай updated_steps)\n"
            "- action='finish' (якщо ціль вже повністю досягнута або виконано всі необхідні дії)\n"
        )

        decision: ReplanDecision = replanner_llm.invoke(prompt)
        action = decision.action if isinstance(decision, ReplanDecision) else decision.get("action")
        reasoning = (
            decision.reasoning if isinstance(decision, ReplanDecision) else decision.get("reasoning", "")
        )

        if action == "finish":
            return {
                "completed": True,
                "messages": [AIMessage(content=f"Виконання завершено: {reasoning}")],
            }
        elif action == "replan":
            updated_steps = (
                decision.updated_steps
                if isinstance(decision, ReplanDecision)
                else decision.get("updated_steps")
            )
            if updated_steps:
                if step_idx + len(updated_steps) > MAX_PLAN_STEPS:
                    raise ValueError(
                        "Оновлений план не може містити більше "
                        f"{MAX_PLAN_STEPS} кроків"
                    )
                return {
                    "plan": [*plan[:step_idx], *updated_steps],
                    "messages": [
                        AIMessage(
                            content=f"План оновлено ({reasoning}):\n"
                            + "\n".join(f"- {s}" for s in updated_steps)
                        )
                    ],
                }

        # continue — залишаємо план і переходимо далі
        return {
            "messages": [AIMessage(content=f"Replanner: продовжуємо за планом ({reasoning})")]
        }

    return replanner_node


def create_plan_and_execute_graph(
    planner_llm: Any,
    executor_llm_with_tools: Any,
    replanner_llm: Any,
    tools: list[BaseTool] | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    interrupt_after: list[str] | None = None,
):
    """Створює та компілює граф Plan-and-Execute.

    ``interrupt_after`` призначений для контрольованих демонстрацій і тестів:
    LangGraph збереже стан після вказаного вузла та дозволить продовжити його
    новим екземпляром графа з тим самим ``thread_id``.
    """
    used_tools = tools if tools is not None else ALL_AGENT_TOOLS
    tools_map = {t.name: t for t in used_tools}

    planner = make_planner_node(planner_llm)
    executor = make_executor_node(executor_llm_with_tools, tools_map)
    replanner = make_replanner_node(replanner_llm)

    graph = StateGraph(PlanExecuteState)

    graph.add_node("planner", planner)
    graph.add_node("executor", executor)
    graph.add_node("replanner", replanner)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "executor")
    graph.add_edge("executor", "replanner")
    graph.add_conditional_edges("replanner", should_end)

    return graph.compile(
        checkpointer=checkpointer,
        interrupt_after=interrupt_after,
    )


def get_sqlite_saver(db_path: str = DEFAULT_DB_PATH) -> SqliteSaver:
    """Створює файловий SqliteSaver checkpointer для збереження стану агента."""
    conn = sqlite3.connect(db_path, check_same_thread=False)
    return SqliteSaver(conn)

