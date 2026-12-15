from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Annotated, Any, TypedDict

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field

from guardrails import redact_public_data, tool_guardrail
from knowledge import search_knowledge
from logger import annotate_tool_transports, make_trajectory_event
from prompts import build_finance_messages
from react_runtime import (
    InvocationTimeout,
    execute_tool_calls,
)
from react_runtime import (
    format_tool_error as _format_tool_error,
)
from react_runtime import (
    invoke_with_deadline as _invoke_with_deadline,
)
from react_runtime import (
    tool_calls as _tool_calls,
)
from safety import (
    RunConfig,
    RunStatus,
    is_timed_out,
)
from tools import (
    check_budget_status,
    compare_categories,
    query_transactions,
    summarize_spending,
)

MAX_MESSAGE_HISTORY = 20
REACT_TOOLS = [
    query_transactions,
    summarize_spending,
    compare_categories,
    check_budget_status,
    search_knowledge,
]


class AgentAnswer(BaseModel):
    answer: str = Field(description="Підсумкова відповідь українською мовою.")
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Впевненість від 0 до 1.",
    )
    sources: list[str] = Field(
        default_factory=list,
        description="Назви використаних tools і локальних джерел.",
    )


def _bounded_messages(
    left: list[AnyMessage],
    right: list[AnyMessage],
) -> list[AnyMessage]:
    return add_messages(left, right)[-MAX_MESSAGE_HISTORY:]


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], _bounded_messages]
    step_count: int
    started_at: float
    max_steps: int
    timeout_seconds: float
    loop_threshold: int
    last_call_signature: str | None
    repeat_count: int
    status: RunStatus
    stop_reason: str | None
    error: str | None
    trajectory: list[dict[str, Any]]
    test_id: str
    query: str
    final_answer: AgentAnswer | None
    clock: Callable[[], float]
    event_clock: Callable[[], float]
    agent_name: str


def _message_for_log(message: BaseMessage) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "type": message.type,
        "content": message.content,
    }
    calls = _tool_calls(message)
    if calls:
        payload["tool_calls"] = calls
    if isinstance(message, ToolMessage):
        payload["tool_call_id"] = message.tool_call_id
    return payload


def _messages_for_log(messages: Sequence[BaseMessage]) -> list[dict[str, Any]]:
    return [_message_for_log(message) for message in messages]


def _tool_calls_from_messages(
    messages: Sequence[BaseMessage],
) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for message in messages:
        calls.extend(_tool_calls(message))
    return calls


def _tool_names_from_calls(calls: Sequence[dict[str, Any]]) -> list[str]:
    return list(dict.fromkeys(call["name"] for call in calls))


def _tool_names_from_messages(messages: Sequence[BaseMessage]) -> list[str]:
    names: list[str] = []
    for message in messages:
        for call in getattr(message, "tool_calls", []):
            if call["name"] not in names:
                names.append(call["name"])
    return names


def _tool_outputs_from_messages(messages: Sequence[BaseMessage]) -> list[str]:
    return [
        str(message.content)
        for message in messages
        if isinstance(message, ToolMessage)
    ]


def _partial_answer(
    status: RunStatus,
    stop_reason: str | None,
    error: str | None = None,
) -> AgentAnswer:
    reason = stop_reason or status
    answer = f"Частковий результат. Причина: {reason}."
    if error:
        answer = f"{answer} Помилка: {error}"
    return AgentAnswer(
        answer=answer,
        confidence=0.0 if status == "error" else 0.5,
        sources=[f"guard:{status}"],
    )


def _append_event(
    state: AgentState,
    *,
    node_name: str,
    input_kind: str,
    input_count: int,
    output_kind: str,
    output_count: int,
    tool_names: Sequence[str],
    input_data: Any,
    output_data: Any,
    tool_calls: Sequence[dict[str, Any]] | None = None,
    started_at: float,
    ended_at: float,
    status: RunStatus,
    stop_reason: str | None,
) -> list[dict[str, Any]]:
    event = make_trajectory_event(
        step_number=state.get("step_count", 0),
        node_name=node_name,
        input_kind=input_kind,
        input_count=input_count,
        output_kind=output_kind,
        output_count=output_count,
        tool_names=tool_names,
        input_data=input_data,
        output_data=output_data,
        tool_calls=tool_calls,
        duration_ms=max(0.0, (ended_at - started_at) * 1000),
        status=status,
        stop_reason=stop_reason,
        agent_name=state.get("agent_name"),
    )
    return [*state.get("trajectory", []), event]


def _error_fields(error: Exception) -> dict[str, str]:
    return {
        "status": "error",
        "stop_reason": "error",
        "error": f"{type(error).__name__}: {error}",
    }


def agent_node(
    state: AgentState,
    agent_model: Any,
    default_clock: Callable[[], float],
) -> dict[str, Any]:
    clock = state.get("clock", default_clock)
    event_clock = state.get("event_clock", time.perf_counter)
    event_started = event_clock()
    started = clock()
    current_status = state.get("status", "running")
    messages = state.get("messages", [])

    if current_status != "running":
        return {
            "trajectory": _append_event(
                state,
                node_name="agent",
                input_kind="messages",
                input_count=len(messages),
                output_kind="skipped",
                output_count=0,
                tool_names=[],
                input_data=_messages_for_log(messages),
                output_data={"status": "skipped"},
                started_at=event_started,
                ended_at=event_clock(),
                status=current_status,
                stop_reason=state.get("stop_reason"),
            )
        }

    if is_timed_out(state["started_at"], state["timeout_seconds"], started):
        return _guard_result(
            state,
            "timeout_reached",
            "timeout_reached",
            "agent",
            event_started,
            event_clock,
        )

    next_step = state.get("step_count", 0) + 1
    if next_step > state["max_steps"]:
        event_state = dict(state)
        event_state["step_count"] = next_step
        result = _guard_result(
            event_state,
            "max_steps_reached",
            "max_steps_reached",
            "agent",
            event_started,
            event_clock,
        )
        result["step_count"] = next_step
        return result

    try:
        response = _invoke_with_deadline(
            agent_model,
            messages,
            started_at=state["started_at"],
            timeout_seconds=state["timeout_seconds"],
            clock=clock,
        )
    except InvocationTimeout:
        event_state = dict(state)
        event_state["step_count"] = next_step
        result = _guard_result(
            event_state,
            "timeout_reached",
            "timeout_reached",
            "agent",
            event_started,
            event_clock,
        )
        result["step_count"] = next_step
        return result
    except Exception as error:
        fields = _error_fields(error)
        event_state = dict(state)
        event_state["step_count"] = next_step
        return {
            "step_count": next_step,
            **fields,
            "trajectory": _append_event(
                event_state,
                node_name="agent",
                input_kind="messages",
                input_count=len(messages),
                output_kind="error",
                output_count=0,
                tool_names=[],
                input_data=_messages_for_log(messages),
                output_data={"error": fields["error"]},
                started_at=event_started,
                ended_at=event_clock(),
                status="error",
                stop_reason="error",
            ),
        }

    calls = _tool_calls(response)
    status: RunStatus = "running"
    stop_reason: str | None = None
    after_model = clock()
    if is_timed_out(state["started_at"], state["timeout_seconds"], after_model):
        status = "timeout_reached"
        stop_reason = "timeout_reached"
    elif next_step >= state["max_steps"] and calls:
        status = "max_steps_reached"
        stop_reason = "max_steps_reached"

    event_state = dict(state)
    event_state["step_count"] = next_step
    return {
        "messages": [response],
        "step_count": next_step,
        "status": status,
        "stop_reason": stop_reason,
        "trajectory": _append_event(
            event_state,
            node_name="agent",
            input_kind="messages",
            input_count=len(messages),
            output_kind="tool_request" if calls else "message",
            output_count=len(calls) if calls else int(bool(response.content)),
            tool_names=_tool_names_from_calls(calls),
            input_data=_messages_for_log(messages),
            output_data=_message_for_log(response),
            tool_calls=calls,
            started_at=event_started,
            ended_at=event_clock(),
            status=status,
            stop_reason=stop_reason,
        ),
    }


def _guard_result(
    state: AgentState,
    status: RunStatus,
    stop_reason: str,
    node_name: str,
    event_started: float,
    event_clock: Callable[[], float],
) -> dict[str, Any]:
    messages = state.get("messages", [])
    return {
        "status": status,
        "stop_reason": stop_reason,
        "trajectory": _append_event(
            state,
            node_name=node_name,
            input_kind="messages",
            input_count=len(messages),
            output_kind="skipped",
            output_count=0,
            tool_names=[],
            input_data=_messages_for_log(messages),
            output_data={"status": "skipped"},
            started_at=event_started,
            ended_at=event_clock(),
            status=status,
            stop_reason=stop_reason,
        ),
    }


def route_after_agent(state: AgentState) -> str:
    if state.get("status", "running") != "running":
        return "formatter"
    if not state.get("messages"):
        return "formatter"
    return "tools" if getattr(state["messages"][-1], "tool_calls", []) else "formatter"


def guarded_tools_node(
    state: AgentState,
    tool_node: ToolNode,
    default_clock: Callable[[], float],
    tools: Sequence[BaseTool],
) -> dict[str, Any]:
    clock = state.get("clock", default_clock)
    event_clock = state.get("event_clock", time.perf_counter)
    event_started = event_clock()
    last_message = state["messages"][-1]
    calls = _tool_calls(last_message)
    logged_calls = annotate_tool_transports(
        calls,
        {tool.name: tool for tool in tools},
    )
    agent_name = state.get("agent_name")
    permitted_tools = {
        tool.name
        for tool in tools
        if agent_name is None or tool_guardrail(agent_name, tool.name)
    }

    def invoke_call(call: dict[str, Any]) -> Any:
        single_message = AIMessage(
            content=last_message.content,
            tool_calls=[call],
        )
        return _invoke_with_deadline(
            tool_node,
            {"messages": [*state["messages"][:-1], single_message]},
            started_at=state["started_at"],
            timeout_seconds=state["timeout_seconds"],
            clock=clock,
        )

    execution = execute_tool_calls(
        calls,
        tool_names=permitted_tools,
        invoke_tool=invoke_call,
        loop_threshold=state["loop_threshold"],
        last_signature=state.get("last_call_signature"),
        repeat_count=state.get("repeat_count", 0),
        started_at=state["started_at"],
        timeout_seconds=state["timeout_seconds"],
        clock=clock,
    )

    return {
        "messages": execution.messages,
        "last_call_signature": execution.last_call_signature,
        "repeat_count": execution.repeat_count,
        "status": execution.status,
        "stop_reason": execution.stop_reason,
        "error": execution.error,
        "trajectory": _append_event(
            state,
            node_name="tools",
            input_kind="tool_calls",
            input_count=len(calls),
            output_kind="tool_results",
            output_count=len(execution.messages),
            tool_names=_tool_names_from_calls(calls),
            input_data=_message_for_log(last_message),
            output_data=_messages_for_log(execution.messages),
            tool_calls=logged_calls,
            started_at=event_started,
            ended_at=event_clock(),
            status=execution.status,
            stop_reason=execution.stop_reason,
        ),
    }


def formatter_node(
    state: AgentState,
    finalizer: Any,
    default_clock: Callable[[], float],
) -> dict[str, Any]:
    clock = state.get("clock", default_clock)
    event_clock = state.get("event_clock", time.perf_counter)
    event_started = event_clock()
    messages = state.get("messages", [])
    status: RunStatus = state.get("status", "running")
    stop_reason = state.get("stop_reason")
    error_message = state.get("error")
    tools_used = _tool_names_from_messages(messages)

    if status != "running":
        answer = _partial_answer(status, stop_reason, error_message)
    elif is_timed_out(state["started_at"], state["timeout_seconds"], clock()):
        status = "timeout_reached"
        stop_reason = "timeout_reached"
        answer = _partial_answer(status, stop_reason)
    else:
        payload = {
            "messages": messages,
            "tools_used": tools_used,
            "status": status,
            "stop_reason": stop_reason,
            "error": error_message,
            "query": state.get("query", ""),
        }
        try:
            answer = _invoke_with_deadline(
                finalizer,
                payload,
                started_at=state["started_at"],
                timeout_seconds=state["timeout_seconds"],
                clock=clock,
            )
            if not isinstance(answer, AgentAnswer):
                answer = AgentAnswer.model_validate(answer)
        except InvocationTimeout:
            status = "timeout_reached"
            stop_reason = "timeout_reached"
            answer = _partial_answer(status, stop_reason)
        except Exception as error:
            fields = _error_fields(error)
            answer = _partial_answer("error", fields["stop_reason"], fields["error"])
            status = "error"
            stop_reason = fields["stop_reason"]
            error_message = fields["error"]
        if status == "running" and is_timed_out(
            state["started_at"],
            state["timeout_seconds"],
            clock(),
        ):
            status = "timeout_reached"
            stop_reason = "timeout_reached"
            answer = _partial_answer(status, stop_reason)

    sources = list(dict.fromkeys([*answer.sources, *tools_used]))
    if state.get("agent_name"):
        answer = AgentAnswer.model_validate(
            redact_public_data(answer.model_dump())
        )
    answer = answer.model_copy(update={"sources": sources})
    final_status: RunStatus = status if status != "running" else "completed"
    return {
        "final_answer": answer,
        "status": final_status,
        "stop_reason": stop_reason or "completed",
        "error": error_message,
        "trajectory": _append_event(
            state,
            node_name="formatter",
            input_kind="messages",
            input_count=len(messages),
            output_kind="answer",
            output_count=1,
            tool_names=tools_used,
            input_data=_messages_for_log(messages),
            output_data=answer.model_dump(),
            tool_calls=_tool_calls_from_messages(messages),
            started_at=event_started,
            ended_at=event_clock(),
            status=final_status,
            stop_reason=stop_reason or "completed",
        ),
    }


def build_graph(
    agent_model: Any,
    finalizer: Any,
    *,
    clock: Callable[[], float] = time.monotonic,
    tools: Sequence[BaseTool] | None = None,
    checkpointer: BaseCheckpointSaver | bool | None = None,
) -> CompiledStateGraph:
    allowed_tools = list(REACT_TOOLS if tools is None else tools)
    tool_node = ToolNode(allowed_tools, handle_tool_errors=_format_tool_error)
    workflow = StateGraph(AgentState)
    workflow.add_node("agent", lambda state: agent_node(state, agent_model, clock))
    workflow.add_node(
        "tools",
        lambda state: guarded_tools_node(state, tool_node, clock, allowed_tools),
    )
    workflow.add_node(
        "formatter",
        lambda state: formatter_node(state, finalizer, clock),
    )
    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges(
        "agent",
        route_after_agent,
        {"tools": "tools", "formatter": "formatter"},
    )
    workflow.add_edge("tools", "agent")
    workflow.add_edge("formatter", END)
    return workflow.compile(checkpointer=checkpointer)


def _initial_state(
    query: str,
    config: RunConfig,
    test_id: str,
    started_at: float,
    clock: Callable[[], float],
    *,
    agent_name: str | None = None,
    system_prompt: str | None = None,
) -> AgentState:
    messages = build_finance_messages(query)
    if system_prompt:
        messages[0] = SystemMessage(
            content=f"{messages[0].content}\n\n{system_prompt}"
        )
    return {
        "messages": messages,
        "step_count": 0,
        "started_at": started_at,
        "max_steps": config.max_steps,
        "timeout_seconds": config.timeout_seconds,
        "loop_threshold": config.loop_threshold,
        "last_call_signature": None,
        "repeat_count": 0,
        "status": "running",
        "stop_reason": None,
        "error": None,
        "trajectory": [],
        "test_id": test_id,
        "query": query,
        "clock": clock,
        "event_clock": time.perf_counter,
        **({"agent_name": agent_name} if agent_name is not None else {}),
    }


def _append_runtime_event(
    trajectory: list[dict[str, Any]],
    *,
    query: str,
    step_count: int,
    duration_ms: float,
    status: RunStatus,
    stop_reason: str | None,
    agent_name: str | None = None,
) -> list[dict[str, Any]]:
    if any(event.get("node_name") == "runtime" for event in trajectory):
        return trajectory
    return [
        *trajectory,
        make_trajectory_event(
            step_number=step_count,
            node_name="runtime",
            input_kind="run",
            input_count=1,
            output_kind="status",
            output_count=1,
            tool_names=[],
            input_data={"query": query},
            output_data={"status": status, "stop_reason": stop_reason},
            duration_ms=duration_ms,
            status=status,
            stop_reason=stop_reason,
            agent_name=agent_name,
        ),
    ]


def _result_from_state(
    state: AgentState,
    query: str,
    test_id: str,
    started_at: float,
    clock: Callable[[], float],
) -> dict[str, Any]:
    final_answer = state.get("final_answer")
    answer_payload = (
        final_answer.model_dump()
        if isinstance(final_answer, AgentAnswer)
        else final_answer
    )
    status = state.get("status", "completed")
    stop_reason = state.get("stop_reason", "completed")
    elapsed_ms = round(max(0.0, (clock() - started_at) * 1000), 3)
    trajectory = _append_runtime_event(
        state.get("trajectory", []),
        query=query,
        step_count=state.get("step_count", 0),
        duration_ms=elapsed_ms,
        status=status,
        stop_reason=stop_reason,
        agent_name=state.get("agent_name"),
    )
    return {
        "test_id": test_id,
        "query": query,
        "status": status,
        "stop_reason": stop_reason,
        "error": state.get("error"),
        "step_count": state.get("step_count", 0),
        "tools_used": _tool_names_from_messages(state.get("messages", [])),
        "tool_outputs": _tool_outputs_from_messages(state.get("messages", [])),
        "elapsed_ms": elapsed_ms,
        "final_answer": answer_payload,
        "trajectory": trajectory,
    }


def _fallback_error_result(
    error: Exception,
    query: str,
    test_id: str,
    started_at: float,
    clock: Callable[[], float],
    agent_name: str | None = None,
) -> dict[str, Any]:
    error_message = f"{type(error).__name__}: {error}"
    elapsed_ms = round(max(0.0, (clock() - started_at) * 1000), 3)
    trajectory = _append_runtime_event(
        [],
        query=query,
        step_count=0,
        duration_ms=elapsed_ms,
        status="error",
        stop_reason="error",
        agent_name=agent_name,
    )
    return {
        "test_id": test_id,
        "query": query,
        "status": "error",
        "stop_reason": "error",
        "error": error_message,
        "step_count": 0,
        "tools_used": [],
        "tool_outputs": [],
        "elapsed_ms": elapsed_ms,
        "final_answer": _partial_answer("error", "error", error_message).model_dump(),
        "trajectory": trajectory,
    }


def run_query(
    graph: CompiledStateGraph,
    query: str,
    config: RunConfig,
    test_id: str,
    *,
    clock: Callable[[], float] = time.monotonic,
    agent_name: str | None = None,
    system_prompt: str | None = None,
) -> dict[str, Any]:
    started_at = clock()
    try:
        final_state = graph.invoke(
            _initial_state(
                query,
                config,
                test_id,
                started_at,
                clock,
                agent_name=agent_name,
                system_prompt=system_prompt,
            )
        )
    except Exception as error:
        return _fallback_error_result(
            error, query, test_id, started_at, clock, agent_name=agent_name
        )
    return _result_from_state(final_state, query, test_id, started_at, clock)
