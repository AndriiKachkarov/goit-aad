"""Explicit opt-in LangSmith tracing for synthetic MAS runs."""

from __future__ import annotations

import os
from collections.abc import Awaitable, Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, TypeVar

from langsmith import (
    get_current_run_tree,
    traceable,
)
from langsmith import (
    tracing_context as _langsmith_tracing_context,
)

T = TypeVar("T")
_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})


@dataclass(frozen=True, slots=True)
class LangSmithSettings:
    requested: bool
    enabled: bool
    project: str | None
    missing: tuple[str, ...]


def get_langsmith_settings(
    environ: Mapping[str, str] | None = None,
) -> LangSmithSettings:
    values = os.environ if environ is None else environ
    requested = values.get("LANGSMITH_TRACING", "").strip().lower() in _TRUE_VALUES
    if not requested:
        return LangSmithSettings(False, False, None, ())

    missing = tuple(
        name
        for name in ("LANGSMITH_API_KEY", "LANGSMITH_PROJECT")
        if not values.get(name, "").strip()
    )
    project = values.get("LANGSMITH_PROJECT", "").strip() or None
    return LangSmithSettings(True, not missing, project, missing)


@contextmanager
def tracing_scope(*, live: bool):
    settings = get_langsmith_settings()
    if live and settings.requested and settings.missing:
        missing = ", ".join(settings.missing)
        raise RuntimeError(
            f"LangSmith tracing is enabled but configuration is missing: {missing}"
        )

    enabled = live and settings.enabled
    if enabled:
        context = _langsmith_tracing_context(
            enabled=True,
            project_name=settings.project,
            metadata={"data_classification": "synthetic"},
        )
    else:
        context = _langsmith_tracing_context(enabled=False)

    with context:
        yield LangSmithSettings(
            requested=settings.requested,
            enabled=enabled,
            project=settings.project,
            missing=settings.missing,
        )


def run_traced(
    name: str,
    operation: Callable[[], T],
    *,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[T, str | None]:
    settings = get_langsmith_settings()
    if not settings.enabled:
        return operation(), None

    trace_id: str | None = None

    @traceable(
        name=name,
        project_name=settings.project,
        metadata={
            "data_classification": "synthetic",
            **(dict(metadata) if metadata is not None else {}),
        },
    )
    def traced_operation() -> T:
        nonlocal trace_id
        result = operation()
        run_tree = get_current_run_tree()
        if run_tree is not None:
            trace_id = str(run_tree.id)
        return result

    return traced_operation(), trace_id


async def run_traced_async(
    name: str,
    operation: Callable[[], Awaitable[T]],
    *,
    metadata: Mapping[str, Any] | None = None,
    trace_output: Callable[[T], Any] | None = None,
) -> tuple[T, str | None]:
    settings = get_langsmith_settings()
    if not settings.enabled:
        return await operation(), None

    trace_id: str | None = None
    result_holder: list[T] = []

    @traceable(
        name=name,
        project_name=settings.project,
        metadata={
            "data_classification": "synthetic",
            **(dict(metadata) if metadata is not None else {}),
        },
    )
    async def traced_operation() -> Any:
        nonlocal trace_id
        result = await operation()
        result_holder.append(result)
        run_tree = get_current_run_tree()
        if run_tree is not None:
            trace_id = str(run_tree.id)
        return trace_output(result) if trace_output is not None else result

    traced_operation_result = await traced_operation()
    result = result_holder[0] if result_holder else traced_operation_result
    return result, trace_id
