from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt
from pydantic import BaseModel, ConfigDict, Field, model_validator
model_validator, model_validator

from knowledge import search_knowledge
from prompts import build_finance_messages
from react_runtime import ReactStepResult, run_react_step
from safety import RunConfig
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

    @model_validator(mode="after")
    def require_updated_steps_for_replan(self) -> ReplanDecision:
        if self.action == "replan" and not self.updated_steps:
            raise ValueError(
                "Для action='replan' потрібно передати непорожній updated_steps"
            )
        return self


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
    step_messages: list[BaseMessage]
    pending_risk: dict[str, Any] | None
    step_tool_outputs: list[str]
    step_last_call_signature: str | None
    step_repeat_count: int


# ── Router ───────────────────────────────────────────────────────
def should_end(state: PlanExecuteState) -> Literal["executor", "__end__"]:
    if state.get("pending_risk") is not None:
        return END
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
            "step_messages": [],
            "pending_risk": None,
            "step_tool_outputs": [],
            "step_last_call_signature": None,
            "step_repeat_count": 0,
            "messages": [
                AIMessage(
                    content=f"Сформовано план для досягнення цілі '{goal_text}':\n"
                    + "\n".join(f"{i+1}. {step}" for i, step in enumerate(plan_steps))
                )
            ],
        }

    return planner_node


def _bind_executor_tools(
    llm_with_tools: Any,
    tools_by_name: dict[str, BaseTool],
) -> Any:
    """Expose the complete tool catalog while execution keeps a safe subset."""
    bind_tools = getattr(llm_with_tools, "bind_tools", None)
    if not callable(bind_tools):
        return llm_with_tools

    complete_tools = dict(TOOLS_BY_NAME)
    complete_tools.update(tools_by_name)
    bound = bind_tools(list(complete_tools.values()))
    return llm_with_tools if bound is None else bound


def _bounded_step_messages(messages: list[BaseMessage]) -> list[BaseMessage]:
    return messages[-MAX_MESSAGE_HISTORY:]


def _tool_output_labels(result: ReactStepResult) -> list[str]:
    call_names: dict[str, str] = {}
    for message in result.messages:
        for call in getattr(message, "tool_calls", []):
            if call.get("id"):
                call_names[str(call["id"])] = str(call["name"])

    labels: list[str] = []
    for message in result.messages:
        if getattr(message, "type", "") != "tool":
            continue
        tool_name = call_names.get(str(getattr(message, "tool_call_id", "")))
        prefix = f"{tool_name}: " if tool_name else ""
        labels.append(f"{prefix}{message.content}")
    return labels


def _step_prompt(
    *,
    step_idx: int,
    plan: list[str],
    results: list[str],
) -> str:
    results_context = _format_results_context(results)
    return (
        f"Поточний крок ({step_idx + 1}/{len(plan)}) Plan-and-Execute: "
        f"{plan[step_idx]}\n"
        f"Останні результати виконання:\n{results_context}\n"
        "Виконай цей крок. Якщо потрібен інструмент — виклич відповідний "
        "tool із точними параметрами, а після отримання результатів сформулюй "
        "короткий висновок."
    )


def _result_detail(result: ReactStepResult) -> str:
    outputs = _tool_output_labels(result)
    if outputs:
        return " | ".join(outputs)
    for message in reversed(result.messages):
        if getattr(message, "type", "") == "ai" and getattr(message, "content", ""):
            return str(message.content)
    return result.stop_reason


def make_executor_node(
    llm_with_tools: Any,
    tools_by_name: dict[str, BaseTool],
    *,
    react_config: RunConfig | None = None,
):
    executor_model = _bind_executor_tools(llm_with_tools, tools_by_name)
    safe_tools = [
        tool for name, tool in tools_by_name.items() if name not in RISKY_TOOLS
    ]
    config = react_config or RunConfig()

    def executor_node(state: PlanExecuteState) -> dict[str, Any]:
        """Виконує поточний крок плану через вкладений guarded ReAct loop."""
        step_idx = state.get("current_step", 0)
        plan = state.get("plan", [])
        results = state.get("results", [])

        if step_idx >= len(plan):
            return {
                "completed": True,
                "step_messages": [],
                "step_tool_outputs": [],
                "pending_risk": None,
                "step_last_call_signature": None,
                "step_repeat_count": 0,
            }

        initial_messages = state.get("step_messages") or build_finance_messages(
            _step_prompt(step_idx=step_idx, plan=plan, results=results)
        )
        react_result = run_react_step(
            executor_model,
            _bounded_step_messages(initial_messages),
            safe_tools,
            config,
            risky_tools=frozenset(RISKY_TOOLS),
            last_call_signature=state.get("step_last_call_signature"),
            repeat_count=state.get("step_repeat_count", 0),
        )
        step_messages = _bounded_step_messages(react_result.messages)
        step_outputs = _tool_output_labels(react_result)
        detail = _result_detail(react_result)
        step_text = plan[step_idx]

        if react_result.status == "pending_risk":
            risk = react_result.pending_risk or {}
            call_id = risk.get("call_id", risk.get("id"))
            return {
                "current_step": step_idx,
                "completed": False,
                "step_messages": step_messages,
                "step_tool_outputs": step_outputs,
                "pending_risk": {
                    "name": str(risk["name"]),
                    "args": dict(risk.get("args", {})),
                    "call_id": str(call_id) if call_id is not None else None,
                },
                "step_last_call_signature": react_result.last_call_signature,
                "step_repeat_count": react_result.repeat_count,
                "messages": [
                    AIMessage(
                        content=(
                            f"Крок {step_idx + 1} очікує ризикової дії: "
                            f"{risk}"
                        )
                    )
                ],
            }

        if react_result.status == "completed":
            result_text = f"Крок {step_idx + 1} ({step_text}): {detail}"
            return {
                "current_step": step_idx + 1,
                "results": [*results, result_text],
                "messages": [
                    AIMessage(content=f"Виконано крок {step_idx + 1}: {detail}")
                ],
                "step_messages": [],
                "step_tool_outputs": [],
                "pending_risk": None,
                "step_last_call_signature": None,
                "step_repeat_count": 0,
            }

        failure_text = (
            f"Крок {step_idx + 1} ({step_text}): "
            f"status={react_result.status}; stop_reason={react_result.stop_reason}; "
            f"{detail}"
        )
        return {
            "current_step": step_idx,
            "completed": False,
            "results": [*results, failure_text],
            "messages": [
                AIMessage(
                    content=(
                        f"Крок {step_idx + 1} не завершено "
                        f"(status={react_result.status}): {detail}"
                    )
                )
            ],
            "step_messages": step_messages,
            "step_tool_outputs": step_outputs,
            "pending_risk": None,
            "step_last_call_signature": react_result.last_call_signature,
            "step_repeat_count": react_result.repeat_count,
        }

    return executor_node


def _tool_result_content(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, default=str)


def make_risky_action_node(tools_by_name: dict[str, BaseTool]):
    def risky_action_node(state: PlanExecuteState) -> dict[str, Any]:
        pending_risk = state.get("pending_risk")
        if pending_risk is None:
            return {}

        decision = normalize_hitl_decision(interrupt(pending_risk))
        tool_name = str(pending_risk["name"])
        tool = tools_by_name[tool_name]
        call_id = pending_risk.get("call_id", pending_risk.get("id"))

        if decision.decision == "reject":
            content = (
                f"decision=reject; ВІДХИЛЕНО: "
                f"{decision.reason or 'оператор відхилив ризикову дію'}"
            )
        else:
            args = (
                pending_risk.get("args", {})
                if decision.decision == "approve"
                else decision.args
            )
            validated_args = validate_tool_args(tool, args or {})
            output = tool.invoke(validated_args)
            content = (
                f"decision={decision.decision}; "
                f"args={_tool_result_content(validated_args)}; "
                f"result={_tool_result_content(output)}"
            )

        step_messages = [
            *state.get("step_messages", []),
            ToolMessage(
                content=content,
                tool_call_id=str(call_id or "unknown"),
            ),
        ]
        return {
            "pending_risk": None,
            "step_messages": _bounded_step_messages(step_messages),
            "step_tool_outputs": [
                *state.get("step_tool_outputs", []),
                content,
            ],
        }

    return risky_action_node


def make_replanner_node(replanner_llm: Any):
    def replanner_node(state: PlanExecuteState) -> dict[str, Any]:
        """Оцінює прогрес та вирішує: продовжувати, змінювати план чи завершити."""
        plan = state.get("plan", [])
        step_idx = state.get("current_step", 0)
        results = state.get("results", [])
        results_context = _format_results_context(results)

        if state.get("pending_risk") is not None:
            return {
                "completed": False,
                "messages": [
                    AIMessage(
                        content=(
                            "Виконання призупинено: очікується окрема обробка "
                            "ризикової дії."
                        )
                    )
                ],
            }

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
            if not updated_steps:
                raise ValueError(
                    "Для action='replan' потрібно передати непорожній updated_steps"
                )
            if step_idx + len(updated_steps) > MAX_PLAN_STEPS:
                raise ValueError(
                    "Оновлений план не може містити більше "
                    f"{MAX_PLAN_STEPS} кроків"
                )
            return {
                "plan": [*plan[:step_idx], *updated_steps],
                "step_messages": [],
                "step_tool_outputs": [],
                "pending_risk": None,
                "step_last_call_signature": None,
                "step_repeat_count": 0,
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
    risky_action = make_risky_action_node(tools_map)
    replanner = make_replanner_node(replanner_llm)

    graph = StateGraph(PlanExecuteState)

    graph.add_node("planner", planner)
    graph.add_node("executor", executor)
    graph.add_node("risky_action", risky_action)
    graph.add_node("replanner", replanner)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "executor")
    graph.add_conditional_edges(
        "executor",
        lambda state: "risky_action"
        if state.get("pending_risk") is not None
        else "replanner",
    )
    graph.add_edge("risky_action", "executor")
    graph.add_conditional_edges("replanner", should_end)

    return graph.compile(
        checkpointer=checkpointer,
        interrupt_before=["risky_action"],
        interrupt_after=interrupt_after,
    )


def get_sqlite_saver(db_path: str = DEFAULT_DB_PATH) -> SqliteSaver:
    """Створює файловий SqliteSaver checkpointer для збереження стану агента."""
    conn = sqlite3.connect(db_path, check_same_thread=False)
    return SqliteSaver(conn)

