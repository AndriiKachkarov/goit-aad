import asyncio

import pytest
from google.genai.errors import ClientError
from httpx import HTTPStatusError, Request, Response
from langchain_core.runnables import RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import GoogleRateLimitError

import safety
from mas_langgraph import RouteDecision
from safety import (
    RunConfig,
    canonicalize_tool_call,
    is_timed_out,
    retry_gemini_api_call,
    is_transient_gemini_error,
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

    def flaky_runnable(value: str, **_kwargs: object) -> str:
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


def test_gemini_sdk_retry_excludes_429_but_keeps_transient_server_errors() -> None:
    model = ChatGoogleGenerativeAI(
        model="gemini-test",
        google_api_key="not-used",
        retries=1,
    )
    runnables = (
        model,
        model.bind_tools([]),
        model.with_structured_output(RouteDecision),
    )

    for runnable in runnables:
        wrapped = with_gemini_rate_limit_retry(runnable)
        retry_options = wrapped.kwargs["http_options"].retry_options
        assert retry_options.attempts == 5
        assert 429 not in retry_options.http_status_codes
        assert {503, 504} <= set(retry_options.http_status_codes)


def test_gemini_retry_wrapper_does_not_inject_http_options_into_other_runnables() -> None:
    wrapped = with_gemini_rate_limit_retry(
        RunnableLambda(lambda value: value)
    )

    assert wrapped.invoke("unchanged") == "unchanged"


def test_gemini_rate_limit_budget_resets_for_each_model_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = {"first": 0, "second": 0}
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    async def model_call(name: str) -> str:
        attempts[name] += 1
        if attempts[name] == 1:
            raise ClientError(
                code=429,
                response_json={"error": {"status": "RESOURCE_EXHAUSTED"}},
            )
        return name

    monkeypatch.setattr(safety.asyncio, "sleep", fake_sleep)

    async def run_calls() -> tuple[str, str]:
        first = await retry_gemini_api_call(lambda: model_call("first"))
        second = await retry_gemini_api_call(lambda: model_call("second"))
        return first, second

    assert asyncio.run(run_calls()) == ("first", "second")
    assert attempts == {"first": 2, "second": 2}
    assert sleeps == [60.0, 60.0]


def test_gemini_rate_limit_stops_after_two_consecutive_429s(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = 0
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    async def always_limited() -> None:
        nonlocal attempts
        attempts += 1
        raise ClientError(
            code=429,
            response_json={"error": {"status": "RESOURCE_EXHAUSTED"}},
        )

    monkeypatch.setattr(safety.asyncio, "sleep", fake_sleep)

    with pytest.raises(ClientError):
        asyncio.run(retry_gemini_api_call(always_limited))

    assert attempts == 2
    assert sleeps == [60.0]


def test_gemini_provider_retries_one_transient_503(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = 0
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    async def flaky_provider() -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ClientError(
                code=503,
                response_json={"error": {"status": "UNAVAILABLE"}},
            )
        return "recovered"

    monkeypatch.setattr(safety.asyncio, "sleep", fake_sleep)

    assert asyncio.run(retry_gemini_api_call(flaky_provider)) == "recovered"
    assert attempts == 2
    assert sleeps == [60.0]


def test_gemini_provider_keeps_terminal_503_explicit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = 0
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    async def always_unavailable() -> None:
        nonlocal attempts
        attempts += 1
        raise ClientError(
            code=503,
            response_json={"error": {"status": "UNAVAILABLE"}},
        )

    monkeypatch.setattr(safety.asyncio, "sleep", fake_sleep)

    with pytest.raises(ClientError):
        asyncio.run(retry_gemini_api_call(always_unavailable))

    assert attempts == 2
    assert sleeps == [60.0]


def test_gemini_provider_does_not_retry_non_transient_validation_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = 0

    async def invalid_request() -> None:
        nonlocal attempts
        attempts += 1
        raise ClientError(
            code=400,
            response_json={"error": {"status": "INVALID_ARGUMENT"}},
        )

    monkeypatch.setattr(
        safety.asyncio,
        "sleep",
        lambda _seconds: pytest.fail("validation errors must not sleep"),
    )

    with pytest.raises(ClientError):
        asyncio.run(retry_gemini_api_call(invalid_request))

    assert attempts == 1


def test_status_bearing_http_400_is_not_transient() -> None:
    error = HTTPStatusError(
        "bad request",
        request=Request("POST", "https://example.test"),
        response=Response(400),
    )

    assert is_transient_gemini_error(error) is False


def test_daily_quota_exhaustion_is_not_transient() -> None:
    error = GoogleRateLimitError(
        "429 RESOURCE_EXHAUSTED: quota exceeded for "
        "GenerateRequestsPerDayPerProject-FreeTier; retry in 10h53m."
    )

    assert is_transient_gemini_error(error) is False


def test_minute_quota_exhaustion_remains_transient() -> None:
    error = GoogleRateLimitError(
        "429 RESOURCE_EXHAUSTED: quota exceeded for "
        "GenerateRequestsPerMinutePerProject-FreeTier; retry in 60s."
    )

    assert is_transient_gemini_error(error) is True


def test_daily_quota_exhaustion_is_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = 0

    async def exhausted_provider() -> None:
        nonlocal attempts
        attempts += 1
        raise ClientError(
            code=429,
            response_json={
                "error": {
                    "message": (
                        "You exceeded your current quota. "
                        "GenerateRequestsPerDayPerProject-FreeTier."
                    ),
                    "status": "RESOURCE_EXHAUSTED",
                }
            },
        )

    monkeypatch.setattr(
        safety.asyncio,
        "sleep",
        lambda _seconds: pytest.fail("daily quota errors must not sleep"),
    )

    with pytest.raises(ClientError):
        asyncio.run(retry_gemini_api_call(exhausted_provider))

    assert attempts == 1


def test_langchain_provider_retries_transient_503_but_not_400(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts: dict[str, int] = {"503": 0, "400": 0}
    sleeps: list[float] = []

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    def flaky_runnable(value: str) -> str:
        attempts[value] += 1
        if attempts[value] == 1:
            code = int(value)
            raise ClientError(code=code, response_json={})
        return value

    monkeypatch.setattr("tenacity.nap.time.sleep", fake_sleep)
    retrying = with_gemini_rate_limit_retry(RunnableLambda(flaky_runnable))

    assert retrying.invoke("503") == "503"
    with pytest.raises(ClientError):
        retrying.invoke("400")

    assert attempts == {"503": 2, "400": 1}
    assert sleeps == [60.0]


def test_langchain_rate_limit_budget_resets_for_each_invoke(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts: dict[str, int] = {}
    sleeps: list[float] = []

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    def flaky_runnable(value: str) -> str:
        attempts[value] = attempts.get(value, 0) + 1
        if attempts[value] == 1:
            raise GoogleRateLimitError("rate limited")
        return value

    monkeypatch.setattr("tenacity.nap.time.sleep", fake_sleep)
    wrapped = with_gemini_rate_limit_retry(RunnableLambda(flaky_runnable))

    assert wrapped.invoke("first") == "first"
    assert wrapped.invoke("second") == "second"
    assert attempts == {"first": 2, "second": 2}
    assert sleeps == [60.0, 60.0]
