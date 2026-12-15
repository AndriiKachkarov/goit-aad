import pytest
from langchain_core.runnables import RunnableLambda
from langchain_google_genai.chat_models import GoogleRateLimitError

from safety import (
    RunConfig,
    canonicalize_tool_call,
    is_timed_out,
    update_repeat_guard,
    with_gemini_rate_limit_retry,
)


def test_canonicalize_tool_call_is_independent_of_argument_order() -> None:
    first = canonicalize_tool_call("query_transactions", {"b": 2, "a": 1})
    second = canonicalize_tool_call("query_transactions", {"a": 1, "b": 2})

    assert first == second


def test_repeat_guard_blocks_the_third_identical_call() -> None:
    signature = canonicalize_tool_call("query_transactions", {"a": 1})

    last, count, blocked = update_repeat_guard(None, 0, signature, 3)
    assert (last, count, blocked) == (signature, 1, False)

    last, count, blocked = update_repeat_guard(last, count, signature, 3)
    assert (last, count, blocked) == (signature, 2, False)

    last, count, blocked = update_repeat_guard(last, count, signature, 3)
    assert (last, count, blocked) == (signature, 3, True)


def test_repeat_guard_resets_after_a_different_call() -> None:
    first = canonicalize_tool_call("query_transactions", {"a": 1})
    second = canonicalize_tool_call("query_transactions", {"a": 2})

    last, count, blocked = update_repeat_guard(None, 0, first, 3)
    assert (last, count, blocked) == (first, 1, False)

    last, count, blocked = update_repeat_guard(last, count, second, 3)
    assert (last, count, blocked) == (second, 1, False)


def test_timeout_is_inclusive() -> None:
    assert is_timed_out(10.0, 5.0, 15.0) is True
    assert is_timed_out(10.0, 5.0, 14.99) is False


def test_run_config_has_practical_task_defaults() -> None:
    assert RunConfig().model_dump() == {
        "max_steps": 10,
        "timeout_seconds": 120.0,
        "loop_threshold": 3,
    }


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("max_steps", 0),
        ("timeout_seconds", 0),
        ("loop_threshold", 2),
    ),
)
def test_run_config_rejects_invalid_limits(
    field: str,
    value: int,
) -> None:
    with pytest.raises(ValueError):
        RunConfig(**{field: value})


def test_gemini_rate_limit_retry_retries_once_after_one_minute(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = 0
    sleeps: list[float] = []

    def flaky_runnable(value: str) -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise GoogleRateLimitError("rate limited")
        return f"{value} succeeded"

    def record_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr("tenacity.nap.time.sleep", record_sleep)
    wrapped = with_gemini_rate_limit_retry(RunnableLambda(flaky_runnable))

    assert wrapped.invoke("request") == "request succeeded"
    assert attempts == 2
    assert sleeps == [60.0]
