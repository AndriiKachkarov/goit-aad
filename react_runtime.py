from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from contextvars import copy_context
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from safety import (
    RunConfig,
    RunStatus,
    canonicalize_tool_call,
    is_timed_out,
    update_repeat_guard,
)
from tools import tool_error


class InvocationTimeout(TimeoutError):
    """Виклик моделі або tool не завершився до дедлайну запуску."""


@dataclass(slots=True)
class ReactStepResult:
    status: RunStatus
    messages: list[BaseMessage]
    tool_outputs: list[str]
    tools_used: list[str]
    step_count: int
    stop_reason: str
    pending_risk: dict[str, Any] | None = None
    last_call_signature: str | None = None
    repeat_count: int = 0


@dataclass(slots=True)
class ToolExecutionResult:
    messages: list[ToolMessage]
    last_call_signature: str | None
    repeat_count: int
    status: RunStatus
    stop_reason: str | None
    error: str | None
    pending_risk: dict[str, Any] | None = None


def invoke(target: Any, payload: Any) -> Any:
    if hasattr(target, "invoke"):
        return target.invoke(payload)
    if callable(target):
        return target(payload)
    raise TypeError(f"Runnable object is not invokable: {type(target).__name__}")


def invoke_with_deadline(
    target: Any,
    payload: Any,
    *,
    started_at: float,
    timeout_seconds: float,
    clock: Callable[[], float],
) -> Any:
    remaining = timeout_seconds - (clock() - started_at)
    if remaining <= 0:
        raise InvocationTimeout("вичерпано загальний timeout запуску")

    executor = ThreadPoolExecutor(max_workers=1)
    context = copy_context()
    future = executor.submit(context.run, invoke, target, payload)
    try:
        return future.result(timeout=remaining)
    except FutureTimeout as error:
        future.cancel()
        raise InvocationTimeout(
            "виклик не завершився до дедлайну запуску"
        ) from error
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def tool_calls(message: BaseMessage) -> list[dict[str, Any]]:
    return [
        {
            "name": call["name"],
            "args": call.get("args", {}),
            "id": call.get("id"),
            "type": call.get("type", "tool_call"),
        }
        for call in getattr(message, "tool_calls", [])
    ]


def format_tool_error(error: Exception) -> str:
    return tool_error(f"{type(error).__name__}: {error}")


def is_tool_error(message: ToolMessage) -> bool:
    if message.status == "error":
        return True
    try:
        return json.loads(str(message.content)).get("status") == "error"
    except (TypeError, AttributeError, json.JSONDecodeError):
        return str(message.content).startswith("tool_error:")


def _tool_output(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, default=str)


def _tool_error_message(error: Exception, call_id: str | None) -> ToolMessage:
    return ToolMessage(
        content=format_tool_error(error),
        tool_call_id=call_id or "unknown",
        status="error",
    )


def execute_tool_calls(
    calls: Sequence[dict[str, Any]],
    *,
    tool_names: set[str],
    invoke_tool: Callable[[dict[str, Any]], Any],
    loop_threshold: int,
    last_signature: str | None,
    repeat_count: int,
    started_at: float,
    timeout_seconds: float,
    clock: Callable[[], float],
    risky_tools: frozenset[str] = frozenset(),
) -> ToolExecutionResult:
    """Execute a batch of calls while preserving guard and error semantics."""

    tool_messages: list[ToolMessage] = []
    status: RunStatus = "running"
    stop_reason: str | None = None
    error_message: str | None = None
    pending_risk: dict[str, Any] | None = None

    for call in calls:
        name = call["name"]
        signature = canonicalize_tool_call(name, call.get("args", {}))
        last_signature, repeat_count, blocked = update_repeat_guard(
            last_signature,
            repeat_count,
            signature,
            loop_threshold,
        )
        if blocked:
            status = "loop_detected"
            stop_reason = "loop_detected"
            break
        if name in risky_tools:
            status = "pending_risk"
            stop_reason = "pending_risk"
            pending_risk = dict(call)
            break
        if name not in tool_names:
            status = "tool_error"
            stop_reason = "tool_error"
            error_message = f"невідомий tool: {name}"
            tool_messages.append(
                _tool_error_message(ValueError(error_message), call.get("id"))
            )
            break
        if is_timed_out(started_at, timeout_seconds, clock()):
            status = "timeout_reached"
            stop_reason = "timeout_reached"
            break

        try:
            generated = invoke_tool(call)
            if isinstance(generated, Mapping) and "messages" in generated:
                generated_messages = generated.get("messages", [])
            else:
                generated_messages = generated
            if isinstance(generated_messages, ToolMessage):
                generated_messages = [generated_messages]
            if isinstance(generated_messages, Sequence) and not isinstance(
                generated_messages, (str, bytes)
            ):
                new_messages = [
                    message
                    for message in generated_messages
                    if isinstance(message, ToolMessage)
                ]
            else:
                new_messages = [
                    ToolMessage(
                        content=_tool_output(generated_messages),
                        tool_call_id=call.get("id") or "unknown",
                    )
                ]
        except InvocationTimeout:
            status = "timeout_reached"
            stop_reason = "timeout_reached"
            break
        except Exception as error:
            status = "tool_error"
            stop_reason = "tool_error"
            error_message = format_tool_error(error)
            new_messages = [_tool_error_message(error, call.get("id"))]

        tool_messages.extend(new_messages)
        if not new_messages:
            status = "tool_error"
            stop_reason = "tool_error"
            error_message = f"tool не повернув результат: {name}"
            break
        if any(is_tool_error(message) for message in new_messages):
            status = "tool_error"
            stop_reason = "tool_error"
            error_message = "; ".join(str(message.content) for message in new_messages)
            break
        if is_timed_out(started_at, timeout_seconds, clock()):
            status = "timeout_reached"
            stop_reason = "timeout_reached"
            break

    return ToolExecutionResult(
        messages=tool_messages,
        last_call_signature=last_signature,
        repeat_count=repeat_count,
        status=status,
        stop_reason=stop_reason,
        error=error_message,
        pending_risk=pending_risk,
    )


def _result(
    *,
    status: RunStatus,
    messages: list[BaseMessage],
    tools_used: list[str],
    step_count: int,
    stop_reason: str,
    pending_risk: dict[str, Any] | None = None,
    last_call_signature: str | None = None,
    repeat_count: int = 0,
) -> ReactStepResult:
    outputs = [
        str(message.content)
        for message in messages
        if isinstance(message, ToolMessage)
    ]
    return ReactStepResult(
        status=status,
        messages=messages,
        tool_outputs=outputs,
        tools_used=list(dict.fromkeys(tools_used)),
        step_count=step_count,
        stop_reason=stop_reason,
        pending_risk=pending_risk,
        last_call_signature=last_call_signature,
        repeat_count=repeat_count,
    )


def run_react_step(
    agent_model: Any,
    messages: Sequence[BaseMessage],
    tools: Sequence[Any],
    config: RunConfig,
    *,
    clock: Callable[[], float] = time.monotonic,
    risky_tools: frozenset[str] = frozenset(),
    last_call_signature: str | None = None,
    repeat_count: int = 0,
) -> ReactStepResult:
    """Run one guarded ReAct loop and return an explicit terminal status."""

    started_at = clock()
    current_messages = list(messages)
    tools_by_name = {
        str(getattr(tool, "name", "")): tool
        for tool in tools
        if getattr(tool, "name", None)
    }
    tools_used: list[str] = []
    last_signature = last_call_signature
    step_count = 0

    def finish(**kwargs: Any) -> ReactStepResult:
        return _result(
            **kwargs,
            last_call_signature=last_signature,
            repeat_count=repeat_count,
        )

    while True:
        if is_timed_out(started_at, config.timeout_seconds, clock()):
            return finish(
                status="timeout_reached",
                messages=current_messages,
                tools_used=tools_used,
                step_count=step_count,
                stop_reason="timeout_reached",
            )
        if step_count >= config.max_steps:
            return finish(
                status="max_steps_reached",
                messages=current_messages,
                tools_used=tools_used,
                step_count=step_count,
                stop_reason="max_steps_reached",
            )

        try:
            response = invoke_with_deadline(
                agent_model,
                current_messages,
                started_at=started_at,
                timeout_seconds=config.timeout_seconds,
                clock=clock,
            )
        except InvocationTimeout:
            return finish(
                status="timeout_reached",
                messages=current_messages,
                tools_used=tools_used,
                step_count=step_count,
                stop_reason="timeout_reached",
            )
        except Exception as error:
            error_message = _tool_error_message(error, "model")
            current_messages.append(error_message)
            return finish(
                status="error",
                messages=current_messages,
                tools_used=tools_used,
                step_count=step_count,
                stop_reason="error",
            )

        if not isinstance(response, BaseMessage):
            response = AIMessage(content=str(response))
        current_messages.append(response)
        step_count += 1
        calls = tool_calls(response)
        if is_timed_out(started_at, config.timeout_seconds, clock()):
            return finish(
                status="timeout_reached",
                messages=current_messages,
                tools_used=tools_used,
                step_count=step_count,
                stop_reason="timeout_reached",
            )
        if not calls:
            return finish(
                status="completed",
                messages=current_messages,
                tools_used=tools_used,
                step_count=step_count,
                stop_reason="completed",
            )
        if step_count >= config.max_steps:
            return finish(
                status="max_steps_reached",
                messages=current_messages,
                tools_used=tools_used,
                step_count=step_count,
                stop_reason="max_steps_reached",
            )

        def invoke_call(call: dict[str, Any]) -> Any:
            tool = tools_by_name[call["name"]]
            return invoke_with_deadline(
                tool,
                call.get("args", {}),
                started_at=started_at,
                timeout_seconds=config.timeout_seconds,
                clock=clock,
            )

        execution = execute_tool_calls(
            calls,
            tool_names=set(tools_by_name),
            invoke_tool=invoke_call,
            loop_threshold=config.loop_threshold,
            last_signature=last_signature,
            repeat_count=repeat_count,
            started_at=started_at,
            timeout_seconds=config.timeout_seconds,
            clock=clock,
            risky_tools=risky_tools,
        )
        current_messages.extend(execution.messages)
        tools_used.extend(
            call["name"]
            for call in calls[: len(execution.messages)]
            if call["name"] in tools_by_name and call["name"] not in risky_tools
        )
        last_signature = execution.last_call_signature
        repeat_count = execution.repeat_count
        if execution.status != "running":
            return finish(
                status=execution.status,
                messages=current_messages,
                tools_used=tools_used,
                step_count=step_count,
                stop_reason=execution.stop_reason or execution.status,
                pending_risk=execution.pending_risk,
            )
