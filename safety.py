from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, Literal

from langchain_google_genai.chat_models import GoogleRateLimitError
from pydantic import BaseModel, Field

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
    """Retry Gemini rate-limit responses once after a fixed one-minute wait."""
    with_retry = getattr(runnable, "with_retry", None)
    if not callable(with_retry):
        return runnable
    return with_retry(
        retry_if_exception_type=(GoogleRateLimitError,),
        wait_exponential_jitter=True,
        exponential_jitter_params={
            "initial": 60.0,
            "max": 60.0,
            "exp_base": 1.0,
            "jitter": 0.0,
        },
        stop_after_attempt=2,
    )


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
