"""Supervisor LangGraph для спеціалізованих фінансових агентів."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, ConfigDict, Field

from agent import build_graph, run_query
from guardrails import (
    RateLimiter,
    input_guardrail,
    output_guardrail,
    redact_public_data,
)
from logger import make_trajectory_event
from plan_execute import create_plan_and_execute_graph
from safety import RunConfig, RunStatus, with_gemini_rate_limit_retry
from tools_legacy import (
    check_budget_status,
    compare_categories,
    query_transactions,
    search_knowledge,
    summarize_spending,
)

AgentRole = Literal["billing", "tech", "researcher", "general"]

ROLE_TOOLS: dict[AgentRole, tuple[BaseTool, ...]] = {
    "billing": (check_budget_status, summarize_spending),
    "tech": (query_transactions, summarize_spending, compare_categories),
    "researcher": (search_knowledge,),
    "general": (),
}

ROLE_PROMPTS: dict[AgentRole, str] = {
    "billing": (
        "Ти планувальник бюджету. Створи послідовний план і спирайся на "
        "перевірку лімітів та підсумок витрат."
    ),
    "tech": (
        "Ти аналітик транзакцій. Для сум і кількості операцій викликай "
        "відповідний фінансовий tool; не вигадуй числа. Для запиту про суму "
        "конкретної категорії за період обов'язково викликай "
        "`query_transactions`; не замінюй його `summarize_spending`."
    ),
    "researcher": (
        "Ти дослідник фінансових правил. Для кожного researcher-запиту "
        "обов'язково викликай search_knowledge хоча б один раз, навіть якщо "
        "tech уже передав контекст або готову відповідь. Сформуй відповідь "
        "на основі знайденого документа. Сформуй короткий непорожній запит "
        "для пошуку і явно використай повернений документ у відповіді."
    ),
    "general": (
        "Ти загальний помічник. Відповідай на привітання та ввічливо "
        "скеруй позадоменно-фінансові запити."
    ),
}


class RouteDecision(BaseModel):
    """Структуроване початкове рішення supervisor-а про роль."""

    model_config = ConfigDict(extra="forbid")

    action: AgentRole = Field(description="Роль для обробки запиту.")
    reasoning: str = Field(description="Коротке пояснення маршруту.")


class HandoffDecision(BaseModel):
    """Структуроване рішення про передачу після завершення tech."""

    model_config = ConfigDict(extra="forbid")

    handoff: Literal["researcher"] | None = Field(
        default=None,
        description="Єдина дозволена передача — від успішного tech до researcher.",
    )
    reasoning: str = Field(description="Коротке пояснення рішення про передачу.")


@dataclass(slots=True)
class MASModels:
    router: Runnable[Any, Any]
    handoff_router: Runnable[Any, Any]
    chat: Runnable[Any, Any]
    formatter: Runnable[Any, Any]
    planner: Runnable[Any, Any]
    executor: Runnable[Any, Any]
    replanner: Runnable[Any, Any]


def _merge_trajectory(
    previous: list[dict[str, Any]],
    update: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if len(update) >= len(previous) and update[: len(previous)] == previous:
        return update
    return [*previous, *update]


def _merge_results(previous: list[str], update: list[str]) -> list[str]:
    if len(update) >= len(previous) and update[: len(previous)] == previous:
        return update
    return [*previous, *update]


class MASState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    current_agent: AgentRole
    plan: list[str]
    current_step: int
    results: Annotated[list[str], _merge_results]
    step_count: int
    trajectory: Annotated[list[dict[str, Any]], _merge_trajectory]
    completed: bool
    pending_approval: dict[str, Any] | None
    status: str
    handoff_used: bool
    handoff_count: int
    verified_transaction_summary: dict[str, Any]
    retrieved_documents: list[str]
    route_reasoning: str
    guarded_query: str
    checked_message_count: int


def _raw_latest_user_query(state: MASState) -> str:
    for message in reversed(state.get("messages", [])):
        if isinstance(message, HumanMessage) or getattr(message, "type", "") == "human":
            return str(message.content)
    raise ValueError("MAS state не містить повідомлення користувача")


def _latest_user_query(state: MASState) -> str:
    guarded_query = state.get("guarded_query")
    if guarded_query is not None:
        return guarded_query
    return _raw_latest_user_query(state)


def _route_prompt(state: MASState, *, handoff_check: bool = False) -> str:
    query = _latest_user_query(state)
    if handoff_check:
        latest_result = state.get("results", [""])[-1]
        return (
            "HANDOFF_DECISION\n"
            "Перевір оригінальний запит, а не лише те, що вже відповів tech. "
            "Якщо оригінальний запит одночасно просить факти про транзакції "
            "та рекомендації або загальні правила, обов'язково поверни "
            "handoff='researcher'. Не скасовуй передачу лише тому, що tech "
            "вже додав коротку рекомендацію у свою відповідь. Якщо запит "
            "стосується лише фактів транзакцій, поверни handoff=null.\n"
            "Приклад: «Скільки витрачено на транспорт і як контролювати "
            "ці витрати?» -> handoff='researcher'.\n"
            "Приклад: «Скільки витрачено на транспорт?» -> handoff=null.\n"
            f"Оригінальний запит користувача: {query}\n"
            f"Стислий фінансовий результат: {latest_result}"
        )
    return (
        "Ти supervisor customer-support MAS. Вибери одну роль для запиту: "
        "billing, tech, researcher або general.\n\n"
        "Правила класифікації за наміром, а не за одним ключовим словом:\n"
        "- tech: потрібні факти, суми або підрахунки з журналу транзакцій "
        "(витрати, списання, платежі, операції, сума за період).\n"
        "- researcher: потрібне пояснення загального правила, довідка або "
        "знання без підрахунку персональних транзакцій.\n"
        "- billing: багатокроковий план бюджету, перевірка лімітів або "
        "ризикова дія на кшталт переказу.\n"
        "- general: привітання або запит поза фінансовим доменом.\n\n"
        "Пріоритет: якщо запит одночасно просить факт про транзакції та "
        "рекомендації, спочатку обери tech. Після завершення tech supervisor "
        "може прийняти окреме рішення про передачу до researcher. Не обирай "
        "billing лише через слова «бюджет» або «оптимізація», якщо головне "
        "питання — фактична сума транзакцій.\n\n"
        "Узагальнювальні приклади:\n"
        "- ФАКТИЧНІ ТРАНЗАКЦІЇ: «Скільки витрачено на ресторани за березень?» "
        "-> tech.\n"
        "- ФАКТИЧНІ ТРАНЗАКЦІЇ: «Яка загальна сума списань за категорією "
        "транспорт?» -> tech.\n"
        "- ЗНАННЯ ТА ПРАВИЛА: «Що означає правило 50/30/20?» -> researcher.\n"
        "- ЗНАННЯ ТА ПРАВИЛА: «Поясни загальні правила формування фінансової "
        "подушки.» -> researcher.\n"
        "- ПЛАН БЮДЖЕТУ: «Склади план скорочення необов'язкових витрат.» "
        "-> billing.\n"
        "- РИЗИКОВА ДІЯ: «Переказати 250 грн у резерв після підтвердження.» "
        "-> billing.\n"
        "- ЗМІШАНИЙ ЗАПИТ: «Скільки витрачено на харчування і які поради "
        "допоможуть це контролювати?» -> спочатку tech, потім можлива "
        "передача до researcher.\n\n"
        "Поверни коротке reasoning разом із вибраною роллю.\n"
        f"Запит користувача: {query}"
    )


def _route_decision(value: Any) -> RouteDecision:
    return value if isinstance(value, RouteDecision) else RouteDecision.model_validate(value)


def _handoff_decision(value: Any) -> HandoffDecision:
    if isinstance(value, HandoffDecision):
        return value
    return HandoffDecision.model_validate(value)


def _supervisor_event(
    state: MASState,
    *,
    agent_name: str,
    decision: RouteDecision | HandoffDecision | None,
    status: RunStatus,
) -> dict[str, Any]:
    action = (
        decision.action
        if isinstance(decision, RouteDecision)
        else state.get("current_agent")
        if decision is not None
        else None
    )
    handoff = (
        decision.handoff
        if isinstance(decision, HandoffDecision)
        else None
    )
    return make_trajectory_event(
        step_number=len(state.get("trajectory", [])) + 1,
        node_name="supervisor",
        input_data=redact_public_data({"query": _latest_user_query(state)}),
        output_data=redact_public_data(
            {
                "action": action,
                "handoff": handoff,
                "reasoning": decision.reasoning if decision else "",
            }
        ),
        tool_names=[],
        tool_calls=[],
        duration_ms=0.0,
        status=status,
        stop_reason=None,
        agent_name=agent_name,
    )


def _bind_tools(
    model: Runnable[Any, Any],
    tools: Sequence[BaseTool],
) -> Runnable[Any, Any]:
    bind_tools = getattr(model, "bind_tools", None)
    if not callable(bind_tools):
        return model
    bound = bind_tools(list(tools))
    return with_gemini_rate_limit_retry(model if bound is None else bound)


def _agent_result_text(result: Mapping[str, Any]) -> str:
    final_answer = result.get("final_answer") or {}
    if isinstance(final_answer, Mapping):
        answer = str(final_answer.get("answer", ""))
    else:
        answer = str(getattr(final_answer, "answer", ""))
    return answer


def _tool_payloads(result: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    payloads: list[Mapping[str, Any]] = []
    outputs = result.get("tool_outputs", [])
    if not isinstance(outputs, Sequence) or isinstance(outputs, (str, bytes)):
        return payloads
    for output in outputs:
        value: Any = output
        if isinstance(output, str):
            try:
                value = json.loads(output)
            except json.JSONDecodeError:
                continue
        if isinstance(value, Mapping) and isinstance(value.get("data"), Mapping):
            payloads.append(value)
    return payloads


def build_mas_graph(
    models: MASModels,
    *,
    tools: Mapping[AgentRole, Sequence[BaseTool]] | None = None,
    role_prompts: Mapping[AgentRole, str] | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    interrupt_after: Sequence[str] = (),
    rate_limiter: RateLimiter | None = None,
) -> CompiledStateGraph:
    """Будує supervisor і підлеглі role-specific графи без паралелізму."""
    prompts = {**ROLE_PROMPTS, **(role_prompts or {})}
    role_tools = {
        role: tuple((ROLE_TOOLS if tools is None else tools).get(role, ()))
        for role in ROLE_TOOLS
    }
    limiter = rate_limiter or RateLimiter()

    plan_graph = create_plan_and_execute_graph(
        models.planner,
        models.executor,
        models.replanner,
        tools=list(role_tools["billing"]),
        checkpointer=None,
        restrict_tools=True,
        trace_agent_name="billing",
        dynamic_interrupt=True,
    )

    workflow = StateGraph(MASState)

    def input_guardrails(
        state: MASState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        messages = state.get("messages", [])
        if len(messages) <= state.get("checked_message_count", 0):
            return {}

        query = _raw_latest_user_query(state)
        safe, sanitized_or_reason = input_guardrail(query)
        thread_id = (config.get("configurable") or {}).get("thread_id")
        allowed, rate_reason = (
            limiter.check(thread_id)
            if safe and isinstance(thread_id, str) and thread_id.strip()
            else (False, "Request blocked: trusted session ID is required.")
        )
        reason = sanitized_or_reason if not safe else rate_reason
        is_allowed = safe and allowed
        event_status = "running" if is_allowed else "blocked"
        event = make_trajectory_event(
            step_number=len(state.get("trajectory", [])) + 1,
            node_name="input_guardrail",
            input_data={"message_count": len(messages)},
            output_data={"status": event_status, "reason": reason},
            tool_names=[],
            tool_calls=[],
            duration_ms=0.0,
            status=event_status,
            stop_reason=None if is_allowed else "blocked",
            agent_name="input_guardrail",
        )
        update: dict[str, Any] = {
            "checked_message_count": len(messages),
            "trajectory": [event],
        }
        if not is_allowed:
            return {
                **update,
                "status": "blocked",
                "completed": True,
                "results": [reason],
                "messages": [AIMessage(content=reason)],
            }
        return {**update, "guarded_query": sanitized_or_reason}

    def supervisor(state: MASState) -> dict[str, Any]:
        decision = _route_decision(models.router.invoke(_route_prompt(state)))
        event = _supervisor_event(
            state,
            agent_name="supervisor",
            decision=decision,
            status="running",
        )
        return {
            "current_agent": decision.action,
            "route_reasoning": output_guardrail(decision.reasoning)[0],
            "status": "running",
            "completed": False,
            "pending_approval": None,
            "trajectory": [event],
        }

    def make_role_node(role: AgentRole):
        agent_model = _bind_tools(models.chat, role_tools[role])
        react_graph = build_graph(
            agent_model,
            models.formatter,
            tools=role_tools[role],
            checkpointer=False,
        )

        def role_node(state: MASState) -> dict[str, Any]:
            query = _latest_user_query(state)
            if role == "researcher" and state.get("handoff_used"):
                financial_result = state.get("verified_transaction_summary")
                if not isinstance(financial_result, Mapping):
                    raise RuntimeError(
                        "Researcher handoff requires verified transaction facts."
                    )
                query = (
                    f"Довідкове продовження запиту: {query}\n"
                    "Перевірені факти транзакцій з MCP: "
                    f"{json.dumps(financial_result, ensure_ascii=False)}"
                )
            result = run_query(
                react_graph,
                query,
                RunConfig(),
                f"MAS-{role}",
                agent_name=role,
                system_prompt=prompts[role],
            )
            tools_used = {
                str(name) for name in result.get("tools_used", [])
            }
            if role == "researcher" and "search_knowledge" not in tools_used:
                answer = (
                    "Researcher не зміг завершити відповідь: "
                    "search_knowledge не був викликаний."
                )
                status = "tool_error"
            else:
                answer = output_guardrail(_agent_result_text(result))[0]
                status = str(result["status"])
            update: dict[str, Any] = {
                "messages": [AIMessage(content=answer)],
                "results": [answer],
                "step_count": state.get("step_count", 0)
                + int(result.get("step_count", 0)),
                "trajectory": redact_public_data(result.get("trajectory", [])),
                "status": status,
                "completed": status == "completed",
                "pending_approval": None,
            }
            payloads = _tool_payloads(result)
            if role == "tech":
                transaction = next(
                    (
                        payload["data"]
                        for payload in payloads
                        if isinstance(payload["data"].get("total"), (int, float))
                    ),
                    None,
                )
                if isinstance(transaction, Mapping):
                    update["verified_transaction_summary"] = redact_public_data(
                        dict(transaction)
                    )
            if role == "researcher":
                documents: list[str] = []
                for payload in payloads:
                    candidate = payload["data"].get("documents")
                    if isinstance(candidate, list):
                        documents.extend(str(document) for document in candidate)
                if documents:
                    update["retrieved_documents"] = list(dict.fromkeys(documents))
            return update

        return role_node

    def finalize_billing(state: MASState) -> dict[str, Any]:
        status = "completed" if state.get("completed") else "error"
        return {
            "status": status,
            "completed": status == "completed",
            "pending_approval": None,
        }

    def handoff_supervisor(state: MASState) -> dict[str, Any]:
        if (
            state.get("current_agent") != "tech"
            or state.get("status") != "completed"
            or state.get("handoff_used", False)
        ):
            status = state.get("status", "completed")
            return {
                "completed": status == "completed",
                "status": status,
            }

        try:
            decision = _handoff_decision(
                models.handoff_router.invoke(_route_prompt(state, handoff_check=True))
            )
        except Exception as error:
            message = (
                "Handoff supervisor failed with "
                f"{type(error).__name__}; researcher was not started."
            )
            event = _supervisor_event(
                state,
                agent_name="supervisor",
                decision=None,
                status="error",
            )
            return {
                "completed": False,
                "status": "error",
                "results": [message],
                "trajectory": [event],
            }
        should_handoff = decision.handoff == "researcher"
        event = _supervisor_event(
            state,
            agent_name="supervisor",
            decision=decision,
            status="running" if should_handoff else "completed",
        )
        return {
            "current_agent": "researcher" if should_handoff else "tech",
            "handoff_used": should_handoff,
            "handoff_count": int(state.get("handoff_count", 0))
            + int(should_handoff),
            "completed": not should_handoff,
            "status": "running" if should_handoff else "completed",
            "trajectory": [event],
        }

    workflow.add_node("input_guardrails", input_guardrails)
    workflow.add_node("supervisor", supervisor)
    workflow.add_node("billing", plan_graph)
    workflow.add_node("billing_finalize", finalize_billing)
    workflow.add_node("tech", make_role_node("tech"))
    workflow.add_node("researcher", make_role_node("researcher"))
    workflow.add_node("general", make_role_node("general"))
    workflow.add_node("handoff_supervisor", handoff_supervisor)
    workflow.add_edge(START, "input_guardrails")
    workflow.add_conditional_edges(
        "input_guardrails",
        lambda state: END if state.get("status") == "blocked" else "supervisor",
        {"supervisor": "supervisor", END: END},
    )
    workflow.add_conditional_edges(
        "supervisor",
        lambda state: state["current_agent"],
        {
            "billing": "billing",
            "tech": "tech",
            "researcher": "researcher",
            "general": "general",
        },
    )
    workflow.add_edge("billing", "billing_finalize")
    workflow.add_edge("billing_finalize", END)
    workflow.add_edge("tech", "handoff_supervisor")
    workflow.add_conditional_edges(
        "handoff_supervisor",
        lambda state: "researcher" if state.get("handoff_used") else END,
        {"researcher": "researcher", END: END},
    )
    workflow.add_edge("researcher", END)
    workflow.add_edge("general", END)
    return workflow.compile(
        checkpointer=checkpointer,
        interrupt_after=list(interrupt_after) or None,
    )
