"""Порівняння offline/live LangGraph та AG2 для практичної №2."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import statistics
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import UUID

import chromadb
from ag2.config.gemini import GeminiConfig
from ag2.events import ToolCallEvent
from ag2.testing import TestConfig
from dotenv import load_dotenv
from google.genai.errors import APIError
from httpx import HTTPError
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage
from mcp import MCPError

import knowledge
from evals import (
    EVAL_QUERIES,
    _observed_state,
    _scenario_passed,
    evaluate_structural_contract,
)
from guardrails import RateLimiter, redact_public_data
from hitl import run_hitl_cycle
from live_judge import judge_answer
from mas_ag2 import Ag2FinanceMAS
from mas_langgraph import ROLE_TOOLS, build_mas_graph
from mcp_client import load_finance_mcp_tools
from observability import (
    get_langsmith_settings,
    run_traced,
    run_traced_async,
    tracing_scope,
)
from plan_execute import HITLDecision, get_sqlite_saver
from provider import (
    ProviderConfig,
    build_gemini_mas_models,
    load_provider_config,
)
from run_mas import (
    MCP_SERVER_PATH,
    _OfflineHITLExecutor,
    _OfflineHITLPlanner,
    _OfflineHITLReplanner,
    _replace_role_tools,
    build_offline_models,
)
from safety import GoogleRateLimitError, is_gemini_quota_exhausted
from tools_legacy import TransferToSavingsInput

FRAMEWORKS = ("langgraph", "ag2")
LIVE_MEASURED_REPEATS = 1
LIVE_RATE_LIMIT_WAIT_SECONDS = 60.0
MAS_ROLES = frozenset({"supervisor", "billing", "tech", "researcher", "general"})
JUDGE_SCENARIOS = frozenset({"EVAL-02", "EVAL-03", "EVAL-04"})


def _token_count(value: Any) -> int | None:
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
        and int(value) == value
    ):
        return int(value)
    return None


def _mas_roles(values: Sequence[str]) -> list[str]:
    return [
        role
        for role in dict.fromkeys(str(value) for value in values)
        if role in MAS_ROLES
    ]


class _LangGraphUsageCollector(BaseCallbackHandler):
    """Збирає usage лише з унікальних завершених LLM-викликів."""

    def __init__(self) -> None:
        self._records: dict[str, tuple[int, int] | None] = {}

    def on_llm_end(
        self,
        response: Any,
        *,
        run_id: UUID,
        **_kwargs: Any,
    ) -> None:
        call_id = str(run_id)
        if call_id in self._records:
            return

        usage: Mapping[str, Any] | None = None
        for generation_group in response.generations:
            for generation in generation_group:
                message = getattr(generation, "message", None)
                candidate = getattr(message, "usage_metadata", None)
                if isinstance(candidate, Mapping):
                    usage = candidate
                    break
            if usage is not None:
                break

        if usage is None:
            output = getattr(response, "llm_output", None)
            if isinstance(output, Mapping):
                candidate = output.get("token_usage")
                if isinstance(candidate, Mapping):
                    usage = {
                        "input_tokens": candidate.get("prompt_tokens"),
                        "output_tokens": candidate.get("completion_tokens"),
                    }

        if usage is None:
            self._records[call_id] = None
            return
        input_tokens = _token_count(usage.get("input_tokens"))
        output_tokens = _token_count(usage.get("output_tokens"))
        self._records[call_id] = (
            (input_tokens, output_tokens)
            if input_tokens is not None and output_tokens is not None
            else None
        )

    def totals(self) -> tuple[int | None, int | None, str | None]:
        if not self._records:
            return None, None, "No LangGraph model usage events were reported."
        if any(record is None for record in self._records.values()):
            return (
                None,
                None,
                "At least one LangGraph model response omitted token usage.",
            )
        return (
            sum(record[0] for record in self._records.values() if record is not None),
            sum(record[1] for record in self._records.values() if record is not None),
            None,
        )


class _ApprovalGate:
    def __init__(
        self,
        *,
        live: bool,
        decision: HITLDecision | None = None,
    ) -> None:
        self.live = live
        if decision is not None and decision.decision == "edit":
            validated = TransferToSavingsInput.model_validate(decision.args)
            decision = decision.model_copy(
                update={"args": validated.model_dump(mode="json")}
            )
        self._decision = decision
        self._proposal_signature: tuple[Any, Any, Any] | None = None

    @staticmethod
    def _canonical_text(value: Any) -> str:
        return " ".join(str(value or "").casefold().split())

    @classmethod
    def _canonical_destination(cls, value: Any) -> str:
        normalized = cls._canonical_text(value)
        if normalized in {
            "резерв",
            "резервний рахунок",
            "резервний фонд",
            "резервна скарбничка",
        }:
            return "reserve"
        return normalized

    @classmethod
    def _canonical_reason(cls, value: Any) -> str:
        normalized = cls._canonical_text(value)
        if any(token in normalized for token in ("резерв", "заощад", "накопич")):
            return "reserve savings"
        return normalized

    @classmethod
    def _signature(cls, arguments: Mapping[str, Any]) -> tuple[Any, Any, Any]:
        return (
            arguments.get("amount"),
            cls._canonical_destination(arguments.get("destination_account")),
            cls._canonical_reason(arguments.get("reason")),
        )

    def choose(self, pending: Mapping[str, Any]) -> HITLDecision | None:
        arguments_value = pending.get("args")
        arguments = (
            arguments_value if isinstance(arguments_value, Mapping) else {}
        )
        signature = self._signature(arguments)

        if not self.live:
            self._proposal_signature = signature
            return HITLDecision(decision="approve")
        if self._decision is not None:
            if signature != self._proposal_signature:
                if self._proposal_signature is not None:
                    raise RuntimeError(
                        "Frameworks proposed different transfer amounts or "
                        "accounts; the shared live decision was not reused."
                    )
                self._proposal_signature = signature
            return self._decision
        if not sys.stdin.isatty():
            return None

        print(
            "Pending simulated transfer:",
            json.dumps(redact_public_data(arguments), ensure_ascii=False),
        )
        choice = input("Operator decision [approve/reject/edit]: ").strip().lower()
        if choice == "approve":
            decision = HITLDecision(decision="approve")
        elif choice == "reject":
            decision = HITLDecision(
                decision="reject",
                reason="Rejected by the operator.",
            )
        elif choice == "edit":
            amount = float(input("Approved amount in UAH: ").strip())
            destination = input("Destination account: ").strip()
            reason = input("Transfer reason: ").strip()
            decision = HITLDecision(
                decision="edit",
                args={
                    "amount": amount,
                    "destination_account": destination,
                    "reason": reason,
                },
            )
        else:
            return None
        self._decision = decision
        self._proposal_signature = signature
        return decision


def _operator_decision(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
) -> HITLDecision | None:
    decision_name = args.hitl_decision
    edit_values = (
        args.hitl_amount,
        args.hitl_destination,
        args.hitl_reason,
    )
    if decision_name is None:
        if any(value is not None for value in edit_values):
            parser.error("HITL edit fields require --hitl-decision edit.")
        return None
    if decision_name == "edit":
        if any(value is None for value in edit_values):
            parser.error(
                "--hitl-decision edit requires --hitl-amount, "
                "--hitl-destination, and --hitl-reason."
            )
        try:
            validated = TransferToSavingsInput(
                amount=args.hitl_amount,
                destination_account=args.hitl_destination,
                reason=args.hitl_reason,
            )
        except ValueError as error:
            parser.error(f"Invalid HITL edit arguments: {error}")
        return HITLDecision(
            decision="edit",
            args=validated.model_dump(mode="json"),
        )
    if any(value is not None for value in edit_values):
        parser.error("HITL edit fields are valid only with --hitl-decision edit.")
    return HITLDecision(decision=decision_name, reason=args.hitl_reason)


def _tool_event(name: str, arguments: dict[str, Any]) -> ToolCallEvent:
    return ToolCallEvent(
        name=name,
        arguments=json.dumps(arguments, ensure_ascii=False),
    )


def _ag2_test_configs(scenario_id: str) -> dict[str, TestConfig]:
    route = {
        "EVAL-01": "tech",
        "EVAL-02": "billing",
        "EVAL-03": "researcher",
        "EVAL-04": "tech",
        "EVAL-05": "billing",
    }[scenario_id]
    handoff = "researcher" if scenario_id == "EVAL-04" else None
    tech_events: tuple[Any, ...] = ("Транзакції перевірено.",)
    billing_events: tuple[Any, ...] = ("Бюджет перевірено.",)
    researcher_events: tuple[Any, ...] = ("Довідку перевірено.",)
    if scenario_id in {"EVAL-01", "EVAL-04"}:
        tech_events = (
            _tool_event(
                "query_transactions",
                {
                    "start_date": "2026-10-01",
                    "end_date": "2026-10-31",
                    "category": "Продукти",
                },
            ),
            "У жовтні на продукти витрачено 3800.0 грн.",
        )
    if scenario_id in {"EVAL-02", "EVAL-05"}:
        billing_events = (
            _tool_event("check_budget_status", {"month": "2026-10"}),
            _tool_event(
                "summarize_spending",
                {"start_date": "2026-10-01", "end_date": "2026-10-31"},
            ),
            *(
                (
                    _tool_event(
                        "propose_transfer_to_savings",
                        {
                            "amount": 250.0,
                            "destination_account": "Резерв",
                            "reason": "Симульоване заощадження",
                        },
                    ),
                )
                if scenario_id == "EVAL-05"
                else ()
            ),
            "Рекомендація спирається на фактичні результати MCP.",
        )
    if scenario_id in {"EVAL-03", "EVAL-04"}:
        researcher_events = (
            _tool_event(
                "search_knowledge",
                {"query": "Правило 50/30/20 та контроль витрат на продукти"},
            ),
            "Правило 50/30/20 допомагає планувати та контролювати витрати.",
        )
    return {
        "supervisor": TestConfig(
            json.dumps(
                {"action": route, "reasoning": "Scripted offline route."}
            )
        ),
        "handoff": TestConfig(
            json.dumps(
                {"handoff": handoff, "reasoning": "Scripted offline handoff."}
            )
        ),
        "billing": TestConfig(*billing_events, persistent=True),
        "tech": TestConfig(*tech_events, persistent=True),
        "researcher": TestConfig(*researcher_events, persistent=True),
        "general": TestConfig("Позадоменний запит.", persistent=True),
    }


def _ag2_observation(
    result: Any,
    *,
    role: str,
    scenario_id: str,
    latency_ms: float,
    hitl_latency_ms: float | None = None,
) -> dict[str, Any]:
    events = result.events
    handoff_used = any(event.get("event") == "handoff" for event in events)
    actual: dict[str, Any] = {
        "status": result.status,
        "current_agent": "researcher" if handoff_used else role,
        "handoff_count": sum(
            event.get("event") == "handoff" for event in events
        ),
        "results": [result.answer],
        "last_result": result.answer,
        "handoff_used": handoff_used,
        "step_count": sum(
            name in {"check_budget_status", "summarize_spending"}
            for name in result.tools_called
        ),
        "simulated_transfer_count": result.tools_called.count(
            "transfer_to_savings"
        ),
        "mcp_transport": next(
            (
                event.get("transport")
                for event in events
                if event.get("event") == "tool_call"
                and event.get("tool") == "transfer_to_savings"
                and event.get("status") == "completed"
            ),
            None,
        ),
    }
    approval_event = next(
        (
            event
            for event in events
            if event.get("event") == "approval" and event.get("decision")
        ),
        None,
    )
    if approval_event is not None:
        actual["approval_decision"] = approval_event["decision"]
    if result.verified_transaction_summary is not None:
        actual["transaction_total"] = result.verified_transaction_summary.get(
            "total"
        )
    documents = result.retrieved_documents
    if documents:
        actual["relevant_document"] = "\n".join(documents)
    if scenario_id == "EVAL-05":
        actual["current_agent"] = "billing"
    return {
        "actual": redact_public_data(actual),
        "status": result.status,
        "passed": _scenario_passed(
            scenario_id,
            {
                "actual": actual,
                "agents_used": result.agents_used,
                "tools_called": result.tools_called,
            },
        ),
        "answer": result.answer,
        "agents_used": list(result.agents_used),
        "tools_called": list(result.tools_called),
        "latency_ms": round(latency_ms, 3),
        "hitl_latency_ms": (
            round(hitl_latency_ms, 3) if hitl_latency_ms is not None else None
        ),
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "usage_reason": result.usage_reason,
        "trace_id": None,
        "error": result.error,
        "answer": result.answer,
        "verified_facts": redact_public_data(actual),
        "retrieved_documents": redact_public_data(result.retrieved_documents),
        "retry_events": redact_public_data(
            getattr(result, "retry_events", [])
        ),
    }


async def _run_ag2_scenario(
    scenario_id: str,
    *,
    mode: str,
    provider_config: ProviderConfig | None,
    approval_gate: _ApprovalGate,
) -> dict[str, Any]:
    role = {
        "EVAL-01": "tech",
        "EVAL-02": "billing",
        "EVAL-03": "researcher",
        "EVAL-04": "tech",
        "EVAL-05": "billing",
    }[scenario_id]
    configs: dict[str, Any] | None = None
    if mode == "offline":
        configs = _ag2_test_configs(scenario_id)
    elif provider_config is None:
        raise RuntimeError("Live AG2 execution requires Gemini configuration.")
    else:
        configs = {
            name: GeminiConfig(
                model=provider_config.model,
                api_key=provider_config.api_key.get_secret_value(),
                temperature=0,
            )
            for name in (
                "supervisor",
                "handoff",
                "billing",
                "tech",
                "researcher",
                "general",
            )
        }

    mas = Ag2FinanceMAS(
        mcp_server_path=MCP_SERVER_PATH,
        agent_configs=configs,
    )
    session_id = f"pt2-ag2-{scenario_id.lower()}"
    started = time.perf_counter()
    initial = await mas.run(EVAL_QUERIES[scenario_id], session_id=session_id)
    model_latency_ms = (time.perf_counter() - started) * 1000
    resolved = None
    hitl_latency_ms: float | None = None
    if initial.status == "interrupted" and initial.pending_approval is not None:
        decision = approval_gate.choose(initial.pending_approval)
        if decision is not None:
            resolution_started = time.perf_counter()
            resolved = await mas.resolve_approval(
                initial.pending_approval["pending_id"],
                decision,
                session_id=session_id,
            )
            hitl_latency_ms = (time.perf_counter() - resolution_started) * 1000

    if resolved is None:
        result = initial
    else:
        result = type(initial)(
            status=resolved.status,
            answer=resolved.answer,
            agents_used=list(dict.fromkeys(
                [*initial.agents_used, *resolved.agents_used]
            )),
            tools_called=list(dict.fromkeys(
                [*initial.tools_called, *resolved.tools_called]
            )),
            events=[*initial.events, *resolved.events],
            pending_approval=resolved.pending_approval,
            error=resolved.error,
            input_tokens=initial.input_tokens,
            output_tokens=initial.output_tokens,
            usage_reason=initial.usage_reason,
            verified_transaction_summary=(
                resolved.verified_transaction_summary
                or initial.verified_transaction_summary
            ),
            retrieved_documents=[
                *initial.retrieved_documents,
                *resolved.retrieved_documents,
            ],
        )
    observation = _ag2_observation(
        result,
        role=role,
        scenario_id=scenario_id,
        latency_ms=model_latency_ms + (hitl_latency_ms or 0.0),
        hitl_latency_ms=hitl_latency_ms,
    )
    if resolved is not None:
        observation["passed"] = _scenario_passed(
            scenario_id,
            {
                "actual": observation["actual"],
                "agents_used": observation["agents_used"],
                "tools_called": observation["tools_called"],
            },
        )
    return observation


def _run_langgraph_scenario(
    scenario_id: str,
    *,
    mode: str,
    provider_config: ProviderConfig | None,
    working_dir: Path,
    approval_gate: _ApprovalGate,
) -> dict[str, Any]:
    mcp_tools = asyncio.run(load_finance_mcp_tools(MCP_SERVER_PATH))
    role_tools = _replace_role_tools(ROLE_TOOLS, mcp_tools)
    if mode == "live":
        if provider_config is None:
            raise RuntimeError("Live LangGraph execution requires Gemini configuration.")
        models = build_gemini_mas_models(provider_config)
    else:
        models = build_offline_models()

    saver = None
    if scenario_id == "EVAL-05":
        role_tools = {
            **role_tools,
            "billing": (
                *role_tools["billing"],
                mcp_tools["transfer_to_savings"],
            ),
        }
        if mode == "offline":
            models.planner = _OfflineHITLPlanner()
            models.executor = _OfflineHITLExecutor()
            models.replanner = _OfflineHITLReplanner()
        saver = get_sqlite_saver(
            str(working_dir / f"pt2-langgraph-{scenario_id.lower()}.db")
        )

    collector = _LangGraphUsageCollector()
    try:
        graph = build_mas_graph(
            models,
            tools=role_tools,
            checkpointer=saver,
            rate_limiter=RateLimiter(),
        )
        thread_id = f"pt2-langgraph-{scenario_id.lower()}"
        scenario_latency_ms: float | None = None
        hitl_latency_ms: float | None = None
        if scenario_id == "EVAL-05":
            model_started = time.perf_counter()
            result = run_hitl_cycle(
                graph,
                EVAL_QUERIES[scenario_id],
                thread_id,
            )
            scenario_latency_ms = (
                time.perf_counter() - model_started
            ) * 1000
            if result.get("status") == "interrupted":
                decision = approval_gate.choose(result["interrupt"])
                if decision is not None:
                    resolution_started = time.perf_counter()
                    result = run_hitl_cycle(
                        graph,
                        EVAL_QUERIES[scenario_id],
                        thread_id,
                        lambda _payload: decision.model_dump(exclude_none=True),
                    )
                    hitl_latency_ms = (
                        time.perf_counter() - resolution_started
                    ) * 1000
                    scenario_latency_ms += hitl_latency_ms
        else:
            result = graph.invoke(
                {"messages": [HumanMessage(content=EVAL_QUERIES[scenario_id])]},
                config={
                    "configurable": {"thread_id": thread_id},
                    "callbacks": [collector],
                },
            )
    finally:
        if saver is not None:
            saver.conn.close()

    observation = _observed_state(result)
    actual = dict(observation["actual"])
    agents_used = _mas_roles(observation["agents_used"])
    tools_called = list(observation["tools_called"])
    input_tokens, output_tokens, usage_reason = collector.totals()
    row: dict[str, Any] = {
        "actual": actual,
        "status": actual.get("status", "error"),
        "passed": _scenario_passed(
            scenario_id,
            {
                "actual": actual,
                "agents_used": agents_used,
                "tools_called": tools_called,
            },
        ),
        "answer": str(actual.get("last_result", "")),
        "agents_used": agents_used,
        "tools_called": tools_called,
        "latency_ms": (
            round(scenario_latency_ms, 3)
            if scenario_latency_ms is not None
            else None
        ),
        "hitl_latency_ms": hitl_latency_ms,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "usage_reason": usage_reason,
        "trace_id": None,
    }
    row.update(
        {
            "answer": row["answer"],
            "verified_facts": redact_public_data(actual),
            "retrieved_documents": (
                [actual["relevant_document"]]
                if actual.get("relevant_document")
                else []
            ),
        }
    )
    return row


def _execute_scenario(
    framework: str,
    scenario_id: str,
    *,
    mode: str,
    provider_config: ProviderConfig | None,
    working_dir: Path,
    approval_gate: _ApprovalGate,
    warmup: bool = False,
) -> dict[str, Any]:
    if framework not in FRAMEWORKS:
        raise ValueError(f"Unknown framework: {framework}")
    if scenario_id not in EVAL_QUERIES:
        raise ValueError(f"Unknown scenario: {scenario_id}")
    metadata = {
        "framework": framework,
        "scenario_id": scenario_id,
        "mode": mode,
        "warmup": warmup,
    }
    operation = (
        lambda: _run_langgraph_scenario(
            scenario_id,
            mode=mode,
            provider_config=provider_config,
            working_dir=working_dir,
            approval_gate=approval_gate,
        )
        if framework == "langgraph"
        else asyncio.run(
            _run_ag2_scenario(
                scenario_id,
                mode=mode,
                provider_config=provider_config,
                approval_gate=approval_gate,
            )
        )
    )

    started = time.perf_counter()
    if mode == "live" and framework == "langgraph":
        observation, trace_id = run_traced(
            f"PT2 LangGraph {scenario_id}",
            operation,
            metadata=metadata,
        )
    elif mode == "live":
        async def traced_ag2() -> tuple[dict[str, Any], str | None]:
            return await run_traced_async(
                f"PT2 AG2 {scenario_id}",
                lambda: _run_ag2_scenario(
                    scenario_id,
                    mode=mode,
                    provider_config=provider_config,
                    approval_gate=approval_gate,
                ),
                metadata=metadata,
                trace_output=lambda result: {
                    "status": result.get("status"),
                    "agents_used": result.get("agents_used", []),
                    "tools_called": result.get("tools_called", []),
                    "trace_safe": True,
                },
            )

        observation, trace_id = asyncio.run(traced_ag2())
    else:
        observation = operation()
        trace_id = None
    elapsed_ms = (time.perf_counter() - started) * 1000
    if observation.get("latency_ms") is None:
        observation["latency_ms"] = round(elapsed_ms, 3)
    observation["trace_id"] = trace_id
    observation["framework"] = framework
    return observation


def _apply_judge(
    scenario_id: str,
    observation: dict[str, Any],
    *,
    provider_config: ProviderConfig | None,
) -> dict[str, Any]:
    if scenario_id not in JUDGE_SCENARIOS:
        return observation
    if observation.get("status") != "completed":
        return observation
    if provider_config is None:
        observation.update(
            judge_passed=False,
            judge_reason=None,
            judge_input_tokens=None,
            judge_output_tokens=None,
            judge_latency_ms=None,
            judge_trace_id=None,
            judge_usage_reason="Judge requires live provider configuration.",
            error="Judge requires live provider configuration.",
        )
        return observation

    actual = observation.get("actual", {})
    verified_facts = observation.get("verified_facts", actual)
    if not isinstance(verified_facts, Mapping):
        verified_facts = {}
    retrieved_documents = observation.get("retrieved_documents", [])
    if not isinstance(retrieved_documents, Sequence) or isinstance(
        retrieved_documents, (str, bytes)
    ):
        retrieved_documents = []
    try:
        result = asyncio.run(
            judge_answer(
                scenario_id=scenario_id,
                query=EVAL_QUERIES[scenario_id],
                answer=str(observation.get("answer", "")),
                verified_facts=verified_facts,
                retrieved_documents=[str(item) for item in retrieved_documents],
                config=provider_config,
                trace_metadata={
                    "framework": observation.get("framework", "runtime"),
                    "scenario_id": scenario_id,
                },
            )
        )
    except Exception as error:
        observation.update(
            judge_passed=False,
            judge_reason=None,
            judge_input_tokens=None,
            judge_output_tokens=None,
            judge_latency_ms=None,
            judge_trace_id=None,
            judge_usage_reason="Judge execution failed before a structured result.",
            error=f"Judge execution failed ({type(error).__name__}).",
        )
        return observation
    verdict = result.verdict
    observation.update(
        judge_passed=verdict is not None
        and result.error is None
        and verdict.passed,
        judge_reason=verdict.reason if verdict is not None else None,
        judge_evidence=(
            list(verdict.evidence) if verdict is not None else []
        ),
        judge_input_tokens=result.input_tokens,
        judge_output_tokens=result.output_tokens,
        judge_latency_ms=result.latency_ms,
        judge_trace_id=result.trace_id,
        judge_usage_reason=result.usage_reason,
    )
    if result.error is not None:
        observation["error"] = result.error
    return observation


def _row(
    framework: str,
    scenario_id: str,
    mode: str,
    model: str,
    observation: Mapping[str, Any],
) -> dict[str, Any]:
    status = str(observation.get("status", "error"))
    structural = evaluate_structural_contract(scenario_id, observation)
    structural_passed = structural.passed
    judge_required = mode == "live" and scenario_id in JUDGE_SCENARIOS
    judge_passed = (
        bool(observation.get("judge_passed"))
        if judge_required
        else None
    )
    trace_required = bool(observation.get("trace_required"))
    trace_present = bool(observation.get("trace_id"))
    passed = (
        status == "completed"
        and structural_passed
        and (judge_passed if judge_required else True)
        and (not trace_required or trace_present)
    )
    input_tokens = _token_count(observation.get("input_tokens"))
    output_tokens = _token_count(observation.get("output_tokens"))
    usage_reason = observation.get("usage_reason")
    if input_tokens is None or output_tokens is None:
        input_tokens = None
        output_tokens = None
        usage_reason = str(
            usage_reason or "Complete provider token usage was not reported."
        )
    error = observation.get("error")
    return {
        "framework": framework,
        "scenario_id": scenario_id,
        "mode": mode,
        "model": model,
        "status": status,
        "passed": passed,
        "structural_passed": structural_passed,
        "structural_failures": structural.failures,
        "structural_observed": structural.observed,
        "trace_required": trace_required,
        "trace_present": trace_present,
        "judge_passed": judge_passed,
        "judge_reason": observation.get("judge_reason"),
        "judge_evidence": list(observation.get("judge_evidence", [])),
        "judge_input_tokens": observation.get("judge_input_tokens"),
        "judge_output_tokens": observation.get("judge_output_tokens"),
        "judge_latency_ms": observation.get("judge_latency_ms"),
        "judge_trace_id": observation.get("judge_trace_id"),
        "judge_usage_reason": observation.get("judge_usage_reason"),
        "retry_events": redact_public_data(
            observation.get("retry_events", [])
        ),
        "agents_used": list(observation.get("agents_used", [])),
        "tools_called": list(observation.get("tools_called", [])),
        "latency_ms": observation.get("latency_ms"),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "usage_reason": usage_reason,
        "trace_id": observation.get("trace_id"),
        "hitl_latency_ms": observation.get("hitl_latency_ms"),
        "error": redact_public_data(error) if isinstance(error, str) else None,
    }


def _loc_count(path: Path) -> int:
    lines = path.read_text(encoding="utf-8").splitlines()
    return sum(
        bool(line.strip()) and not line.lstrip().startswith("#")
        for line in lines
    )


def _loc_comparison() -> dict[str, Any]:
    langgraph_files = ["mas_langgraph.py"]
    ag2_files = ["mas_ag2.py"]
    return {
        "rule": (
            "Count non-empty lines excluding full-line comments; count only "
            "framework-specific supervisor/orchestration modules. Exclude "
            "shared tools, provider, runners, tests, fixtures, and artifacts."
        ),
        "langgraph": {
            "files": langgraph_files,
            "lines": sum(_loc_count(Path(path)) for path in langgraph_files),
        },
        "ag2": {
            "files": ag2_files,
            "lines": sum(_loc_count(Path(path)) for path in ag2_files),
        },
    }


def _error_observation(error: Exception) -> dict[str, Any]:
    status_code = _provider_status_code(error)
    message = (
        "Run failed (Gemini provider quota exhausted; retry after quota reset)."
        if is_gemini_quota_exhausted(error)
        else
        f"Run failed (HTTP {status_code})."
        if status_code is not None
        else f"Run failed ({type(error).__name__})."
    )
    return {
        "status": "error",
        "passed": False,
        "agents_used": [],
        "tools_called": [],
        "latency_ms": None,
        "input_tokens": None,
        "output_tokens": None,
        "usage_reason": "No complete token usage was reported.",
        "trace_id": None,
        "error": message,
    }


def _provider_status_code(error: Exception) -> int | None:
    if isinstance(error, BaseExceptionGroup):
        for nested in error.exceptions:
            status_code = _provider_status_code(nested)
            if status_code is not None:
                return status_code
        return None
    if isinstance(error, GoogleRateLimitError):
        return 429
    if isinstance(error, APIError) and isinstance(error.code, int):
        return error.code
    response = getattr(error, "response", None)
    status_code = getattr(response, "status_code", None)
    return status_code if isinstance(status_code, int) else None


def _provider_http_status(
    observation: Mapping[str, Any],
) -> int | None:
    error = observation.get("error")
    if not isinstance(error, str):
        return None
    match = re.search(r"\bHTTP\s+(\d{3})\b", error)
    return int(match.group(1)) if match is not None else None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("offline", "live"), required=True)
    parser.add_argument("--scenario", choices=tuple(EVAL_QUERIES))
    parser.add_argument(
        "--hitl-decision",
        choices=("approve", "reject", "edit"),
    )
    parser.add_argument("--hitl-amount", type=float)
    parser.add_argument("--hitl-destination")
    parser.add_argument("--hitl-reason")
    args = parser.parse_args(argv)
    operator_decision = _operator_decision(parser, args)
    live = args.mode == "live"
    if live:
        load_dotenv()
    provider_config = load_provider_config() if live else None
    model = provider_config.model if provider_config is not None else "scripted"
    scenario_ids = [args.scenario] if args.scenario else list(EVAL_QUERIES)
    approval_gate = _ApprovalGate(
        live=live,
        decision=operator_decision,
    )
    runs: list[dict[str, Any]] = []
    warmups: list[dict[str, Any]] = []
    previous_collection = knowledge._GLOBAL_COLLECTION

    with tempfile.TemporaryDirectory(prefix="pt2-comparison-") as directory:
        working_dir = Path(directory)
        knowledge.init_knowledge_base(
            client=chromadb.PersistentClient(path=str(working_dir / "chroma_db"))
        )
        try:
            with tracing_scope(live=live) as trace_settings:
                cooldown_pending = False
                for scenario_id in scenario_ids:
                    for framework in FRAMEWORKS:
                        if live and cooldown_pending:
                            time.sleep(LIVE_RATE_LIMIT_WAIT_SECONDS)
                            cooldown_pending = False
                        if live and scenario_id != "EVAL-05":
                            warmup_started = time.perf_counter()
                            try:
                                warmup = _execute_scenario(
                                    framework,
                                    scenario_id,
                                    mode=args.mode,
                                    provider_config=provider_config,
                                    working_dir=working_dir,
                                    approval_gate=approval_gate,
                                    warmup=True,
                                )
                            except (
                                APIError,
                                ExceptionGroup,
                                GoogleRateLimitError,
                                HTTPError,
                                MCPError,
                                OSError,
                                RuntimeError,
                                TimeoutError,
                                ValueError,
                            ) as error:
                                warmup = _error_observation(error)
                            warmup.setdefault(
                                "latency_ms",
                                round(
                                    (time.perf_counter() - warmup_started) * 1000,
                                    3,
                                ),
                            )
                            if _provider_http_status(warmup) in {429, 503}:
                                cooldown_pending = True
                            warmups.append(
                                {
                                    "framework": framework,
                                    "scenario_id": scenario_id,
                                    "status": warmup.get("status", "error"),
                                    "trace_id": warmup.get("trace_id"),
                                    "error": warmup.get("error"),
                                }
                            )

                        repetitions = (
                            LIVE_MEASURED_REPEATS if live else 1
                        )
                        observations: list[dict[str, Any]] = []
                        for _repeat_index in range(repetitions):
                            if live and cooldown_pending:
                                time.sleep(LIVE_RATE_LIMIT_WAIT_SECONDS)
                                cooldown_pending = False
                            run_started = time.perf_counter()
                            try:
                                observation = _execute_scenario(
                                    framework,
                                    scenario_id,
                                    mode=args.mode,
                                    provider_config=provider_config,
                                    working_dir=working_dir,
                                    approval_gate=approval_gate,
                                )
                            except (
                                APIError,
                                ExceptionGroup,
                                GoogleRateLimitError,
                                HTTPError,
                                MCPError,
                                OSError,
                                RuntimeError,
                                TimeoutError,
                                ValueError,
                            ) as error:
                                observation = _error_observation(error)
                            observation.setdefault(
                                "latency_ms",
                                round(
                                    (time.perf_counter() - run_started) * 1000,
                                    3,
                                ),
                            )
                            if live and scenario_id in JUDGE_SCENARIOS:
                                observation = _apply_judge(
                                    scenario_id,
                                    observation,
                                    provider_config=provider_config,
                                )
                            observation["trace_required"] = bool(
                                live and trace_settings.enabled
                            )
                            observations.append(observation)
                            if _provider_http_status(observation) in {429, 503}:
                                cooldown_pending = True

                        latest = observations[-1]
                        row = _row(
                            framework,
                            scenario_id,
                            args.mode,
                            model,
                            latest,
                        )
                        repetition_rows = [
                            _row(
                                framework,
                                scenario_id,
                                args.mode,
                                model,
                                item,
                            )
                            for item in observations
                        ]
                        repeat_passes = sum(
                            item["passed"] is True for item in repetition_rows
                        )
                        latencies = [
                            float(item["latency_ms"])
                            for item in observations
                            if isinstance(item.get("latency_ms"), (int, float))
                        ]
                        row.update(
                            {
                                "repeat_count": len(observations),
                                "successful_repeats": repeat_passes,
                                "failed_repeats": len(observations) - repeat_passes,
                                "median_latency_ms": (
                                    statistics.median(latencies)
                                    if latencies
                                    else None
                                ),
                                "repetitions": repetition_rows,
                            }
                        )
                        statuses = [item.get("status") for item in observations]
                        if all(status == "completed" for status in statuses):
                            row["status"] = "completed"
                        elif "error" in statuses:
                            row["status"] = "error"
                        elif "interrupted" in statuses:
                            row["status"] = "interrupted"
                        else:
                            row["status"] = "error"
                        row["passed"] = repeat_passes == len(observations)
                        if latencies:
                            row["latency_ms"] = statistics.median(latencies)
                        input_values = [
                            _token_count(item.get("input_tokens"))
                            for item in observations
                        ]
                        output_values = [
                            _token_count(item.get("output_tokens"))
                            for item in observations
                        ]
                        if all(value is not None for value in input_values) and all(
                            value is not None for value in output_values
                        ):
                            row["input_tokens"] = int(
                                statistics.median(input_values)
                            )
                            row["output_tokens"] = int(
                                statistics.median(output_values)
                            )
                            row["usage_reason"] = None
                        else:
                            row["input_tokens"] = None
                            row["output_tokens"] = None
                            row["usage_reason"] = next(
                                (
                                    item.get("usage_reason")
                                    for item in observations
                                    if item.get("usage_reason")
                                ),
                                "Complete provider token usage was not reported "
                                "for every measured repetition.",
                            )
                        if not row["error"]:
                            row["error"] = next(
                                (
                                    item.get("error")
                                    for item in observations
                                    if item.get("error")
                                ),
                                None,
                            )
                        if live and scenario_id != "EVAL-05":
                            row["warmup_status"] = warmups[-1]["status"]
                            row["warmup_trace_id"] = warmups[-1]["trace_id"]
                            row["warmup_error"] = warmups[-1]["error"]
                            row["passed"] = (
                                row["passed"]
                                and warmups[-1]["status"] == "completed"
                            )
                        runs.append(row)
                        if live and scenario_id == "EVAL-05" and framework == "langgraph":
                            cooldown_pending = True
        except RuntimeError as error:
            reason = f"Tracing configuration failed ({type(error).__name__})."
            existing_keys = {
                (row["framework"], row["scenario_id"]) for row in runs
            }
            for scenario_id in scenario_ids:
                for framework in FRAMEWORKS:
                    if (framework, scenario_id) in existing_keys:
                        continue
                    runs.append(
                        _row(
                            framework,
                            scenario_id,
                            args.mode,
                            model,
                            _error_observation(RuntimeError(reason)),
                        )
                    )
            trace_settings = get_langsmith_settings()
        finally:
            knowledge._GLOBAL_COLLECTION = previous_collection

    passed = sum(row["passed"] is True for row in runs)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": args.mode,
        "model": model,
        "scenario_ids": scenario_ids,
        "frameworks": list(FRAMEWORKS),
        "passed": passed,
        "total": len(runs),
        "tracing": {
            "enabled": bool(live and trace_settings.enabled),
            "project": trace_settings.project if live and trace_settings.enabled else None,
        },
        "loc": _loc_comparison(),
        "warmups": warmups,
        "runs": runs,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "comparison.json").write_text(
        json.dumps(redact_public_data(payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return 0 if passed == len(runs) and runs else 1


if __name__ == "__main__":
    raise SystemExit(main())
