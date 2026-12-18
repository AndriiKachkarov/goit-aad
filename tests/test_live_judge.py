import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import SecretStr

import live_judge
from provider import ProviderConfig


class FakeStructuredRunnable:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.payloads: list[Any] = []

    async def ainvoke(self, payload: Any) -> Any:
        self.payloads.append(payload)
        return self.response


def _config() -> ProviderConfig:
    return ProviderConfig(model="gemini-test", api_key=SecretStr("secret"))


def _run_judge(
    monkeypatch: pytest.MonkeyPatch,
    runnable: FakeStructuredRunnable,
    *,
    scenario_id: str = "EVAL-03",
    query: str = "Explain the 50/30/20 rule.",
    answer: str = "The retrieved rule allocates 50% to needs, 30% to wants, and 20% to savings.",
) -> live_judge.JudgeResult:
    monkeypatch.setattr(
        live_judge,
        "build_gemini_judge_model",
        lambda _config: runnable,
    )
    return asyncio.run(
        live_judge.judge_answer(
            scenario_id=scenario_id,
            query=query,
            answer=answer,
            verified_facts={"rule": "50/30/20"},
            retrieved_documents=[
                "The 50/30/20 rule allocates 50% to needs, 30% to wants, and 20% to savings."
            ],
            config=_config(),
            trace_metadata={"scenario_id": scenario_id},
        )
    )


def test_grounded_eval03_answer_returns_passing_verdict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runnable = FakeStructuredRunnable(
        live_judge.JudgeVerdict(
            passed=True,
            reason="The answer follows the retrieved rule.",
            evidence=["retrieved_documents[0]"],
        )
    )

    result = _run_judge(monkeypatch, runnable)

    assert result.error is None
    assert result.verdict is not None
    assert result.verdict.passed is True
    assert result.verdict.evidence == ["retrieved_documents[0]"]
    assert runnable.payloads


def test_answer_ignoring_retrieved_document_returns_failing_verdict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runnable = FakeStructuredRunnable(
        live_judge.JudgeVerdict(
            passed=False,
            reason="The answer contradicts the retrieved allocation.",
            evidence=["answer"],
        )
    )

    result = _run_judge(
        monkeypatch,
        runnable,
        answer="The rule is 70% needs, 20% wants, and 10% savings.",
    )

    assert result.error is None
    assert result.verdict is not None
    assert result.verdict.passed is False
    assert "contradicts" in result.verdict.reason


def test_malformed_structured_output_is_an_explicit_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runnable = FakeStructuredRunnable(
        {"passed": "not-a-boolean", "reason": "unsafe", "evidence": []}
    )

    result = _run_judge(monkeypatch, runnable)

    assert result.verdict is None
    assert result.error
    assert "structured" in result.error.lower()


def test_judge_trace_payload_is_redacted_before_public_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runnable = FakeStructuredRunnable(
        live_judge.JudgeVerdict(
            passed=True,
            reason="Grounded.",
            evidence=["retrieved_documents[0]"],
        )
    )
    captured: list[Any] = []

    async def fake_run_traced_async(
        _name: str,
        operation: Any,
        *,
        metadata: Any = None,
        trace_output: Any = None,
    ) -> tuple[Any, str]:
        value = await operation()
        captured.append(trace_output(value) if trace_output else value)
        return value, "judge-trace"

    monkeypatch.setattr(live_judge, "run_traced_async", fake_run_traced_async)

    result = _run_judge(
        monkeypatch,
        runnable,
        query="Explain this for user@example.com.",
        answer="Contact user@example.com about the 50/30/20 rule.",
    )

    assert result.trace_id == "judge-trace"
    assert captured
    public_event = captured[0]
    assert "user@example.com" not in repr(public_event)
    assert "[EMAIL_REDACTED]" in repr(public_event)


def test_missing_usage_metadata_is_preserved_as_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runnable = FakeStructuredRunnable(
        SimpleNamespace(
            parsed=live_judge.JudgeVerdict(
                passed=True,
                reason="Grounded.",
                evidence=["retrieved_documents[0]"],
            )
        )
    )

    result = _run_judge(monkeypatch, runnable)

    assert result.error is None
    assert result.input_tokens is None
    assert result.output_tokens is None
    assert result.usage_reason


def test_judge_timeout_is_an_explicit_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class HangingRunnable(FakeStructuredRunnable):
        async def ainvoke(self, payload: Any) -> Any:
            await asyncio.sleep(1)
            return await super().ainvoke(payload)

    monkeypatch.setattr(live_judge, "JUDGE_TIMEOUT_SECONDS", 0.001)
    result = _run_judge(monkeypatch, HangingRunnable(None))

    assert result.verdict is None
    assert result.error
    assert "timeout" in result.error.lower()
