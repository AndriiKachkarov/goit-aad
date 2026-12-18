from __future__ import annotations

import asyncio
import json
import re
from contextvars import ContextVar, Token
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, Literal, TypeVar

from google.genai import types
from google.genai.errors import APIError
from httpx import HTTPError
from langchain_google_genai.chat_models import (
    ChatGoogleGenerativeAI,
    GoogleRateLimitError,
)
from pydantic import BaseModel, Field

TResult = TypeVar("TResult")
GEMINI_RATE_LIMIT_RETRY_SECONDS = 60.0
GEMINI_MAX_ATTEMPTS_PER_CALL = 2
GEMINI_SDK_RETRY_ATTEMPTS = 5
GEMINI_SDK_RETRY_STATUS_CODES = (408, 500, 502, 503, 504, 529)
GEMINI_TRANSIENT_STATUS_CODES = frozenset(
    {408, 429, 500, 502, 503, 504, 529}
)
_RETRY_EVENTS: ContextVar[list[dict[str, Any]] | None] = ContextVar(
    "gemini_retry_events",
    default=None,
)


def begin_retry_telemetry() -> Token[list[dict[str, Any]] | None]:
    return _RETRY_EVENTS.set([])


def end_retry_telemetry(token: Token[list[dict[str, Any]] | None]) -> list[dict[str, Any]]:
    events = list(_RETRY_EVENTS.get() or [])
    _RETRY_EVENTS.reset(token)
    return events


def is_gemini_quota_exhausted(error: BaseException) -> bool:
    response_json = getattr(error, "response_json", None)
    text = f"{error} {response_json}".casefold()
    return bool(
        re.search(
            r"daily\s+quota|generaterequestsperday|generaterequestsperdayper"
            r"project|perday|retry\s+in\s+\d+\s*h",
            text,
        )
    )


def _record_retry_event(error: BaseException, attempt: int, retried: bool) -> None:
    events = _RETRY_EVENTS.get()
    if events is None:
        return
    status = getattr(error, "code", None)
    if not isinstance(status, int):
        response = getattr(error, "response", None)
        candidate = getattr(response, "status_code", None)
        status = candidate if isinstance(candidate, int) else type(error).__name__
    events.append(
        {
            "attempt": attempt,
            "status": status,
            "error_type": type(error).__name__,
            "retried": retried,
        }
    )


def is_transient_gemini_error(error: BaseException) -> bool:
    """Return whether a provider failure is safe to retry."""
    if is_gemini_quota_exhausted(error):
        return False
    if isinstance(error, GoogleRateLimitError):
        return True
    if isinstance(error, HTTPError):
        response = getattr(error, "response", None)
        status_code = getattr(response, "status_code", None)
        return (
            status_code in GEMINI_TRANSIENT_STATUS_CODES
            if isinstance(status_code, int)
            else True
        )
    if isinstance(error, (TimeoutError, ConnectionError)):
        return True
    return (
        isinstance(error, APIError)
        and getattr(error, "code", None) in GEMINI_TRANSIENT_STATUS_CODES
    )


def _contains_gemini_model(
    runnable: Any,
    seen: set[int] | None = None,
) -> bool:
    if isinstance(runnable, ChatGoogleGenerativeAI):
        return True
    visited = seen if seen is not None else set()
    if id(runnable) in visited:
        return False
    visited.add(id(runnable))

    children = [
        getattr(runnable, name, None)
        for name in ("bound", "first", "last")
    ]
    steps = getattr(runnable, "steps", ())
    if isinstance(steps, (list, tuple)):
        children.extend(steps)
    return any(
        child is not None and _contains_gemini_model(child, visited)
        for child in children
    )

RunStatus = Literal[
    "running",
    "completed",
    "max_steps_reached",
    "timeout_reached",
    "loop_detected",
    "tool_error",
    "pending_risk",
    "blocked",
    "error",
]


class RunConfig(BaseModel):
    max_steps: int = Field(default=10, ge=1)
    timeout_seconds: float = Field(default=120.0, gt=0)
    loop_threshold: int = Field(default=3, ge=3)


def with_gemini_rate_limit_retry(runnable: Any) -> Any:
    """Retry bounded transient Gemini failures after a fixed cooldown."""
    bind = getattr(runnable, "bind", None)
    if callable(bind) and _contains_gemini_model(runnable):
        runnable = bind(
            http_options=types.HttpOptions(
                retry_options=types.HttpRetryOptions(
                    attempts=GEMINI_SDK_RETRY_ATTEMPTS,
                    http_status_codes=list(GEMINI_SDK_RETRY_STATUS_CODES),
                )
            )
        )
    with_retry = getattr(runnable, "with_retry", None)
    if not callable(with_retry):
        return runnable
    return with_retry(
        retry_if_exception_type=is_transient_gemini_error,
        wait_exponential_jitter=True,
        exponential_jitter_params={
            "initial": GEMINI_RATE_LIMIT_RETRY_SECONDS,
            "max": GEMINI_RATE_LIMIT_RETRY_SECONDS,
            "exp_base": 1.0,
            "jitter": 0.0,
        },
        stop_after_attempt=GEMINI_MAX_ATTEMPTS_PER_CALL,
    )


async def retry_gemini_api_call(
    operation: Callable[[], Awaitable[TResult]],
) -> TResult:
    """Retry one AG2 Gemini provider call once for transient failures."""
    for attempt in range(GEMINI_MAX_ATTEMPTS_PER_CALL):
        try:
            return await operation()
        except Exception as error:
            if (
                not is_transient_gemini_error(error)
                or attempt + 1 >= GEMINI_MAX_ATTEMPTS_PER_CALL
            ):
                _record_retry_event(error, attempt + 1, False)
                raise
            _record_retry_event(error, attempt + 1, True)
            await asyncio.sleep(GEMINI_RATE_LIMIT_RETRY_SECONDS)
    raise RuntimeError("Gemini retry loop ended without a response.")


def canonicalize_tool_call(name: str, arguments: Mapping[str, Any]) -> str:
    return json.dumps(
        {"name": name, "arguments": arguments},
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )


def update_repeat_guard(
    last_signature: str | None,
    repeat_count: int,
    current_signature: str,
    threshold: int,
) -> tuple[str, int, bool]:
    count = repeat_count + 1 if current_signature == last_signature else 1
    return current_signature, count, count >= threshold


def is_timed_out(
    started_at: float,
    timeout_seconds: float,
    now: float,
) -> bool:
    return now - started_at >= timeout_seconds
