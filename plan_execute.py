from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Callable, Mapping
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

from guardrails import redact_public_data, tool_guardrail

model_validator, model_validator

from logger import annotate_tool_transports, make_trajectory_event
from knowledge import search_knowledge
from prompts import build_finance_messages
from react_runtime import ReactStepResult, run_react_step
from safety import RunConfig, RunStatus, with_gemini_rate_limit_retry
from tools import TOOLS
from tools_legacy import TransferToSavingsInput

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
    trajectory: list[dict[str, Any]]


# ── Router ───────────────────────────────────────────────────────
def should_end(state: PlanExecuteState) -> Literal["executor", "__end__"]:
    if state.get("pending_risk") is not None:
        return END
    if state.get("completed", False):
        return END
    return "executor"


# ── Node Factories ───────────────────────────────────────────────
def make_planner_node(
    planner_llm: Any,
    available_tools: list[str] | None = None,
):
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

        tool_descriptions = {
            "query_transactions": "вибірка транзакцій за датами та категорією",
            "summarize_spending": "підсумок витрат за категоріями",
            "compare_categories": "порівняння двох категорій витрат",
            "check_budget_status": "аудит перевищення місячних лімітів",
            "search_knowledge": "пошук довідкових фінансових правил",
            "transfer_to_savings": "ризиковий переказ у заощадження через HITL",
        }
        selected_tools = (
            list(tool_descriptions)
            if available_tools is None
            else available_tools
        )
        available_tools_text = "\n".join(
            f"- {name} ({tool_descriptions.get(name, 'доменний tool')})"
            for name in selected_tools
        )
        prompt = (
            f"Користувач звернувся із запитом:\n\"{user_query}\"\n\n"
            "Склади послідовний, конкретний план досягнення цілі з 2-5 кроків.\n"
            "Використовуй лише доступні інструменти:\n"
            f"{available_tools_text}\n"
            "Для переказу після підтвердження обов'язково виклич "
            "`transfer_to_savings` з повними аргументами. Не проси "
            "користувача підтверджувати текстом: runtime сам запускає HITL. "
            "Зберігай період: жовтень 2026 = `2026-10`.\n"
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
    *,
    restrict_tools: bool = False,
) -> Any:
    """Expose the complete tool catalog while execution keeps a safe subset."""
    bind_tools = getattr(llm_with_tools, "bind_tools", None)
    if not callable(bind_tools):
        return llm_with_tools

    if restrict_tools:
        available_tools = list(tools_by_name.values())
    else:
        complete_tools = dict(TOOLS_BY_NAME)
        complete_tools.update(tools_by_name)
        available_tools = list(complete_tools.values())
    bound = bind_tools(available_tools)
    return with_gemini_rate_limit_retry(
        llm_with_tools if bound is None else bound
    )


def _trace_plan_node(
    node: Callable[[PlanExecuteState], dict[str, Any]],
    *,
    node_name: str,
    agent_name: str,
):
    def traced_node(state: PlanExecuteState) -> dict[str, Any]:
        started = time.perf_counter()
        update = node(state)
        event = make_trajectory_event(
            step_number=len(state.get("trajectory", [])) + 1,
            node_name=node_name,
            input_data=redact_public_data(
                {
                    "current_step": state.get("current_step", 0),
                    "plan": state.get("plan", []),
                }
            ),
            output_data=redact_public_data(
                {
                    "current_step": update.get(
                        "current_step", state.get("current_step", 0)
                    ),
                    "completed": update.get(
                        "completed", state.get("completed", False)
                    ),
                    "results": update.get("results", state.get("results", [])),
                }
            ),
            tool_names=[],
            tool_calls=[],
            duration_ms=(time.perf_counter() - started) * 1000,
            status="completed" if update.get("completed", False) else "running",
            stop_reason=None,
            agent_name=agent_name,
        )
        return {
            **update,
            "trajectory": [
                *redact_public_data(state.get("trajectory", [])),
                event,
            ],
        }

    return traced_node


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
    restrict_tools: bool = False,
    trace_agent_name: str | None = None,
):
    executor_model = _bind_executor_tools(
        llm_with_tools,
        tools_by_name,
        restrict_tools=restrict_tools,
    )
    safe_tools = [
        tool
        for name, tool in tools_by_name.items()
        if name not in RISKY_TOOLS
        and (
            trace_agent_name is None
            or tool_guardrail(trace_agent_name, name)
        )
    ]
    config = react_config or RunConfig()

    def executor_node(state: PlanExecuteState) -> dict[str, Any]:
        """Виконує поточний крок плану через вкладений guarded ReAct loop."""
        started = time.perf_counter()
        step_idx = state.get("current_step", 0)
        plan = state.get("plan", [])
        results = state.get("results", [])

        def finish(
            update: dict[str, Any],
            *,
            tool_calls: list[dict[str, Any]] | None = None,
            status: RunStatus = "running",
        ) -> dict[str, Any]:
            if trace_agent_name is None:
                return update
            sanitized_update: dict[str, Any] = {}
            for key, value in update.items():
                if key == "messages":
                    sanitized_update[key] = [
                        message.model_copy(
                            update={
                                "content": redact_public_data(message.content),
                                **(
                                    {
                                        "tool_calls": redact_public_data(
                                            message.tool_calls
                                        )
                                    }
                                    if isinstance(message, AIMessage)
                                    else {}
                                ),
                            }
                        )
                        if isinstance(message, BaseMessage)
                        else redact_public_data(message)
                        for message in value
                    ]
                elif key == "results":
                    sanitized_update[key] = redact_public_data(value)
                else:
                    sanitized_update[key] = value
            update = sanitized_update
            calls = annotate_tool_transports(tool_calls or [], tools_by_name)
            event = make_trajectory_event(
                step_number=len(state.get("trajectory", [])) + 1,
                node_name="executor",
                input_data=redact_public_data(
                    {"current_step": step_idx, "plan": plan}
                ),
                output_data=redact_public_data(
                    {
                        "status": status,
                        "results": update.get("results", results),
                    }
                ),
                tool_names=[str(call["name"]) for call in calls],
                tool_calls=redact_public_data(calls),
                duration_ms=(time.perf_counter() - started) * 1000,
                status=status,
                stop_reason=None if status == "completed" else status,
                agent_name=trace_agent_name,
            )
            return {
                **update,
                "trajectory": [
                    *redact_public_data(state.get("trajectory", [])),
                    event,
                ],
            }

        if step_idx >= len(plan):
            return finish(
                {
                    "completed": True,
                    "step_messages": [],
                    "step_tool_outputs": [],
                    "pending_risk": None,
                    "step_last_call_signature": None,
                    "step_repeat_count": 0,
                },
                status="completed",
            )

        initial_messages = state.get("step_messages") or build_finance_messages(
            _step_prompt(step_idx=step_idx, plan=plan, results=results)
        )
        react_result = run_react_step(
            executor_model,
            _bounded_step_messages(initial_messages),
            safe_tools,
            config,
            risky_tools=frozenset(RISKY_TOOLS.intersection(tools_by_name)),
            last_call_signature=state.get("step_last_call_signature"),
            repeat_count=state.get("step_repeat_count", 0),
        )
        step_messages = _bounded_step_messages(react_result.messages)
        step_outputs = _tool_output_labels(react_result)
        detail = _result_detail(react_result)
        step_text = plan[step_idx]
        tool_calls = [
            call
            for message in react_result.messages
            for call in getattr(message, "tool_calls", [])
        ]

        if react_result.status == "pending_risk":
            risk = react_result.pending_risk or {}
            call_id = risk.get("call_id", risk.get("id"))
            return finish(
                {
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
                },
                tool_calls=tool_calls,
                status="pending_risk",
            )

        if react_result.status == "completed":
            result_text = f"Крок {step_idx + 1} ({step_text}): {detail}"
            return finish(
                {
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
                },
                tool_calls=tool_calls,
                status="completed",
            )

        failure_text = (
            f"Крок {step_idx + 1} ({step_text}): "
            f"status={react_result.status}; stop_reason={react_result.stop_reason}; "
            f"{detail}"
        )
        return finish(
            {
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
            },
            tool_calls=tool_calls,
            status=react_result.status,
        )

    return executor_node


def _tool_result_content(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, default=str)


def make_risky_action_node(
    tools_by_name: dict[str, BaseTool],
    *,
    agent_name: str | None = None,
):
    def risky_action_node(state: PlanExecuteState) -> dict[str, Any]:
        pending_risk = state.get("pending_risk")
        if pending_risk is None:
            return {}

        tool_name = str(pending_risk["name"])
        if tool_name not in RISKY_TOOLS or tool_name not in tools_by_name:
            raise ValueError(f"Unregistered risky tool: {tool_name!r}")
        if agent_name is not None and agent_name != "billing":
            raise PermissionError(
                f"Agent {agent_name!r} cannot request {tool_name!r}"
            )

        args = pending_risk.get("args")
        if not isinstance(args, Mapping):
            raise ValueError("Risky tool arguments must be a mapping")
        call_id = pending_risk.get("call_id", pending_risk.get("id"))
        if not call_id:
            raise ValueError("Risky tool call is missing its call ID")
        matched_call = any(
            call.get("id") == call_id
            and call.get("name") == tool_name
            and call.get("args") == dict(args)
            for message in state.get("step_messages", [])
            for call in getattr(message, "tool_calls", [])
        )
        if not matched_call:
            raise ValueError("Risky tool does not match the pending model call")

        interrupt_payload = {
            "tool_name": tool_name,
            "call_id": str(call_id),
            "agent_name": agent_name,
            "args": dict(args),
        }
        decision = normalize_hitl_decision(interrupt(interrupt_payload))
        tool = tools_by_name[tool_name]

        if decision.decision == "reject":
            content = (
                f"decision=reject; ВІДХИЛЕНО: "
                f"{decision.reason or 'оператор відхилив ризикову дію'}"
            )
            executed_args: dict[str, Any] | None = None
            output = None
        else:
            requested_args = (
                dict(args) if decision.decision == "approve" else decision.args
            )
            validated_args = TransferToSavingsInput.model_validate(
                requested_args or {}
            ).model_dump(mode="python")
            validated_args = validate_tool_args(tool, validated_args)
            output = tool.invoke(validated_args)
            executed_args = validated_args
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
        update = {
            "pending_risk": None,
            "step_messages": _bounded_step_messages(step_messages),
            "step_tool_outputs": [
                *state.get("step_tool_outputs", []),
                content,
            ],
        }
        if agent_name is not None:
            status: RunStatus = (
                "blocked" if decision.decision == "reject" else "completed"
            )
            logged_calls = (
                annotate_tool_transports(
                    [
                        {
                            "name": tool_name,
                            "args": executed_args,
                            "id": str(call_id),
                            "type": "tool_call",
                        }
                    ],
                    tools_by_name,
                )
                if executed_args is not None
                else []
            )
            event = make_trajectory_event(
                step_number=len(state.get("trajectory", [])) + 1,
                node_name="risky_action",
                input_data=redact_public_data(interrupt_payload),
                output_data=redact_public_data(
                    {
                        "decision": decision.decision,
                        "reason": decision.reason,
                        "args": executed_args,
                        "result": output,
                    }
                ),
                tool_names=[tool_name] if logged_calls else [],
                tool_calls=redact_public_data(logged_calls),
                duration_ms=0.0,
                status=status,
                stop_reason="rejected" if decision.decision == "reject" else None,
                agent_name=agent_name,
            )
            update["trajectory"] = [
                *redact_public_data(state.get("trajectory", [])),
                event,
            ]
        return update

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
    restrict_tools: bool = False,
    trace_agent_name: str | None = None,
    dynamic_interrupt: bool = False,
):
    """Створює та компілює граф Plan-and-Execute.

    ``interrupt_after`` призначений для контрольованих демонстрацій і тестів:
    LangGraph збереже стан після вказаного вузла та дозволить продовжити його
    новим екземпляром графа з тим самим ``thread_id``.
    """
    used_tools = tools if tools is not None else ALL_AGENT_TOOLS
    tools_map = {t.name: t for t in used_tools}

    planner = make_planner_node(planner_llm, list(tools_map))
    replanner = make_replanner_node(replanner_llm)
    if trace_agent_name is not None:
        planner = _trace_plan_node(
            planner,
            node_name="planner",
            agent_name=trace_agent_name,
        )
        replanner = _trace_plan_node(
            replanner,
            node_name="replanner",
            agent_name=trace_agent_name,
        )
    executor = make_executor_node(
        executor_llm_with_tools,
        tools_map,
        restrict_tools=restrict_tools,
        trace_agent_name=trace_agent_name,
    )
    risky_action = make_risky_action_node(
        tools_map,
        agent_name=trace_agent_name,
    )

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
        interrupt_before=[] if dynamic_interrupt else ["risky_action"],
        interrupt_after=interrupt_after,
    )


def get_sqlite_saver(db_path: str = DEFAULT_DB_PATH) -> SqliteSaver:
    """Створює файловий SqliteSaver checkpointer для збереження стану агента."""
    conn = sqlite3.connect(db_path, check_same_thread=False)
    return SqliteSaver(conn)

