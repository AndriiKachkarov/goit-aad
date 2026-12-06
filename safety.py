from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, Field

RunStatus = Literal[
    "running",
    "completed",
    "max_steps_reached",
    "timeout_reached",
    "loop_detected",
    "tool_error",
    "pending_risk",
    "error",
]


class RunConfig(BaseModel):
    max_steps: int = Field(default=10, ge=1)
    timeout_seconds: float = Field(default=120.0, gt=0)
    loop_threshold: int = Field(default=3, ge=3)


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
