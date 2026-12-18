from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field, ValidationError

from guardrails import redact_public_data
from observability import run_traced_async
from provider import ProviderConfig, build_gemini_judge_model


class JudgeVerdict(BaseModel):
    passed: bool
    reason: str
    evidence: list[str] = Field(default_factory=list)


class JudgeResult(BaseModel):
    verdict: JudgeVerdict | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    usage_reason: str | None = None
    latency_ms: float
    trace_id: str | None = None
    error: str | None = None


JUDGE_TIMEOUT_SECONDS = 120.0


_JUDGE_CRITERIA: dict[str, str] = {
    "EVAL-02": (
        "The recommendation must use both the verified budget status and "
        "verified spending summary."
    ),
    "EVAL-03": (
        "The explanation must be grounded in the retrieved 50/30/20 "
        "document and must not contradict it."
    ),
    "EVAL-04": (
        "The answer must preserve the verified 3800.0 total and provide an "
        "actionable recommendation grounded in the retrieved document."
    ),
}


def _judge_messages(
    *,
    scenario_id: str,
    query: str,
    answer: str,
    verified_facts: Mapping[str, Any],
    retrieved_documents: Sequence[str],
) -> list[object]:
    criteria = _JUDGE_CRITERIA.get(
        scenario_id,
        "The answer must be supported by the verified facts and retrieved documents.",
    )
    payload = json.dumps(
        {
            "scenario_id": scenario_id,
            "query": query,
            "answer": answer,
            "verified_facts": dict(verified_facts),
            "retrieved_documents": list(retrieved_documents),
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return [
        SystemMessage(
            content=(
                "You are a read-only quality judge. Return only the requested "
                "structured verdict. Do not route work, call tools, approve "
                "transfers, or rewrite the answer.\n"
                f"Acceptance criteria: {criteria}"
            )
        ),
        HumanMessage(content=payload),
    ]


def _usage_from_response(response: Any) -> tuple[int | None, int | None]:
    candidates = [response]
    for attribute in ("raw", "message", "response_metadata"):
        candidate = getattr(response, attribute, None)
        if candidate is not None:
            candidates.append(candidate)

    for candidate in candidates:
        usage = (
            candidate
            if isinstance(candidate, Mapping)
            else getattr(candidate, "usage_metadata", None)
        )
        if not isinstance(usage, Mapping):
            usage = (
                candidate.get("token_usage")
                if isinstance(candidate, Mapping)
                else getattr(candidate, "token_usage", None)
            )
        if not isinstance(usage, Mapping):
            continue
        input_tokens = usage.get("input_tokens", usage.get("prompt_token_count"))
        output_tokens = usage.get(
            "output_tokens",
            usage.get("candidates_token_count"),
        )
        if isinstance(input_tokens, int) or isinstance(output_tokens, int):
            return (
                input_tokens if isinstance(input_tokens, int) else None,
                output_tokens if isinstance(output_tokens, int) else None,
            )
    return None, None


def _parsed_verdict(response: Any) -> JudgeVerdict:
    parsed = getattr(response, "parsed", response)
    if isinstance(parsed, JudgeVerdict):
        return parsed
    if isinstance(parsed, BaseModel):
        parsed = parsed.model_dump()
    if not isinstance(parsed, Mapping):
        raise TypeError("Judge returned a non-structured response.")
    return JudgeVerdict.model_validate(parsed)


def _safe_result_for_trace(
    result: JudgeResult,
    *,
    scenario_id: str,
    query: str,
    answer: str,
    verified_facts: Mapping[str, Any],
    retrieved_documents: Sequence[str],
) -> dict[str, Any]:
    return redact_public_data(
        {
            "scenario_id": scenario_id,
            "query": query,
            "answer": answer,
            "verified_facts": dict(verified_facts),
            "retrieved_documents": list(retrieved_documents),
            "verdict": result.verdict.model_dump() if result.verdict else None,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "usage_reason": result.usage_reason,
            "latency_ms": result.latency_ms,
            "error": result.error,
        }
    )


async def judge_answer(
    *,
    scenario_id: str,
    query: str,
    answer: str,
    verified_facts: Mapping[str, Any],
    retrieved_documents: Sequence[str],
    config: ProviderConfig,
    trace_metadata: Mapping[str, Any],
) -> JudgeResult:
    started = time.perf_counter()
    safe_metadata = redact_public_data(dict(trace_metadata))

    async def operation() -> JudgeResult:
        input_tokens: int | None = None
        output_tokens: int | None = None
        try:
            runnable = build_gemini_judge_model(config)
            response = await asyncio.wait_for(
                runnable.ainvoke(
                    _judge_messages(
                        scenario_id=scenario_id,
                        query=query,
                        answer=answer,
                        verified_facts=verified_facts,
                        retrieved_documents=retrieved_documents,
                    )
                )
                ,
                timeout=JUDGE_TIMEOUT_SECONDS,
            )
            input_tokens, output_tokens = _usage_from_response(response)
            verdict = _parsed_verdict(response)
            usage_reason = (
                None
                if input_tokens is not None and output_tokens is not None
                else "Judge response did not report complete token usage."
            )
            return JudgeResult(
                verdict=verdict,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                usage_reason=usage_reason,
                latency_ms=round((time.perf_counter() - started) * 1000, 3),
            )
        except asyncio.TimeoutError:
            return JudgeResult(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                usage_reason="Judge provider call timed out before completion.",
                latency_ms=round((time.perf_counter() - started) * 1000, 3),
                error="Judge provider timeout.",
            )
        except (ValidationError, TypeError, ValueError) as exc:
            return JudgeResult(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                usage_reason=(
                    "Judge usage was unavailable because structured output failed."
                ),
                latency_ms=round((time.perf_counter() - started) * 1000, 3),
                error=f"Invalid structured judge output: {redact_public_data(str(exc))}",
            )
        except Exception as exc:
            return JudgeResult(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                usage_reason="Judge provider call failed before complete usage was reported.",
                latency_ms=round((time.perf_counter() - started) * 1000, 3),
                error=f"Judge provider error: {redact_public_data(str(exc))}",
            )

    result, trace_id = await run_traced_async(
        f"PT2 judge {scenario_id}",
        operation,
        metadata={"framework": "judge", **safe_metadata},
        trace_output=lambda result: _safe_result_for_trace(
            result,
            scenario_id=scenario_id,
            query=query,
            answer=answer,
            verified_facts=verified_facts,
            retrieved_documents=retrieved_documents,
        ),
    )
    return result.model_copy(update={"trace_id": trace_id})
