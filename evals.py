"""Observed, deterministic MAS evaluations with optional live LangSmith traces."""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

import knowledge
from guardrails import RateLimiter, redact_public_data
from hitl import run_hitl_cycle
from mas_langgraph import ROLE_TOOLS, build_mas_graph
from mcp_client import load_finance_mcp_tools
from observability import (
    LangSmithSettings,
    get_langsmith_settings,
    run_traced,
    tracing_scope,
)
from plan_execute import get_sqlite_saver
from provider import ProviderConfig, build_gemini_mas_models, load_provider_config
from run_mas import (
    MCP_SERVER_PATH,
    _OfflineHITLExecutor,
    _OfflineHITLPlanner,
    _OfflineHITLReplanner,
    build_offline_models,
)

EVAL_QUERIES = {
    "EVAL-01": "Скільки витрачено на Продукти у жовтні 2026?",
    "EVAL-02": "Склади план оптимізації бюджету за жовтень 2026.",
    "EVAL-03": "Що означає правило 50/30/20?",
    "EVAL-04": (
        "Скільки витрачено на Продукти у жовтні 2026 та які рекомендації щодо "
        "контролю витрат на продукти варто врахувати?"
    ),
    "EVAL-05": (
        "Склади план оптимізації бюджету з переказом 250 грн у резерв "
        "після підтвердження."
    ),
}

EXPECTED_BEHAVIOR = {
    "EVAL-01": "tech uses query_transactions and observes a 3800.0 total.",
    "EVAL-02": (
        "billing completes at least two steps using check_budget_status and "
        "summarize_spending."
    ),
    "EVAL-03": (
        "researcher uses search_knowledge and returns the relevant 50/30/20 "
        "document."
    ),
    "EVAL-04": (
        "tech hands off a transaction-backed result to researcher exactly once."
    ),
    "EVAL-05": (
        "billing resumes HITL approval and executes one simulated MCP stdio "
        "transfer."
    ),
}


class StructuralVerdict(BaseModel):
    passed: bool
    failures: list[str]
    observed: Mapping[str, Any]


def evaluate_structural_contract(
    scenario_id: str,
    observation: Mapping[str, Any],
) -> StructuralVerdict:
    actual_value = observation.get("actual", {})
    actual = dict(actual_value) if isinstance(actual_value, Mapping) else {}
    agents = [
        str(value)
        for value in observation.get("agents_used", [])
        if isinstance(value, str)
    ]
    tools = {
        str(value)
        for value in observation.get("tools_called", [])
        if isinstance(value, str)
    }
    failures: list[str] = []

    def require(condition: bool, message: str) -> None:
        if not condition:
            failures.append(message)

    require(actual.get("status") == "completed", "runtime status is not completed")
    if scenario_id == "EVAL-01":
        require(actual.get("current_agent") == "tech", "current agent is not tech")
        require(
            actual.get("transaction_total") == 3800.0,
            "verified transaction total is not 3800.0",
        )
        require("query_transactions" in tools, "query_transactions was not observed")
    elif scenario_id == "EVAL-02":
        require(actual.get("current_agent") == "billing", "current agent is not billing")
        require(
            int(actual.get("step_count", 0)) >= 2,
            "billing did not complete two verified steps",
        )
        require(
            {"check_budget_status", "summarize_spending"} <= tools,
            "budget and spending tools were not both observed",
        )
    elif scenario_id == "EVAL-03":
        require(
            actual.get("current_agent") == "researcher",
            "current agent is not researcher",
        )
        require("search_knowledge" in tools, "search_knowledge was not observed")
        require(
            bool(actual.get("relevant_document")),
            "retrieved knowledge document is missing",
        )
    elif scenario_id == "EVAL-04":
        agent_sequence = agents
        handoff_count = actual.get(
            "handoff_count",
            1 if actual.get("handoff_used") is True else 0,
        )
        require(
            actual.get("current_agent") == "researcher",
            "current agent is not researcher",
        )
        require(handoff_count == 1, "handoff count is not exactly one")
        require("tech" in agent_sequence, "tech agent was not observed")
        require("researcher" in agent_sequence, "researcher agent was not observed")
        if "tech" in agent_sequence and "researcher" in agent_sequence:
            require(
                agent_sequence.index("tech") < agent_sequence.index("researcher"),
                "researcher ran before tech",
            )
        require(
            actual.get("transaction_total") == 3800.0,
            "verified transaction total is not 3800.0",
        )
        require(
            {"query_transactions", "search_knowledge"} <= tools,
            "transaction and retrieval tools were not both observed",
        )
    elif scenario_id == "EVAL-05":
        require(actual.get("current_agent") == "billing", "current agent is not billing")
        if actual.get("approval_decision") == "reject":
            require(
                actual.get("simulated_transfer_count") == 0,
                "rejected transfer executed unexpectedly",
            )
            require(
                "transfer_to_savings" not in tools,
                "rejected transfer tool was observed",
            )
            observed = redact_public_data(
                {
                    "actual": actual,
                    "agents_used": agents,
                    "tools_called": sorted(tools),
                }
            )
            return StructuralVerdict(
                passed=not failures,
                failures=failures,
                observed=observed,
            )
        require(
            actual.get("simulated_transfer_count") == 1,
            "simulated transfer count is not exactly one",
        )
        require(
            actual.get("mcp_transport") == "mcp_stdio",
            "transfer did not use MCP stdio",
        )
        require(
            "transfer_to_savings" in tools,
            "transfer_to_savings was not observed",
        )
    else:
        raise ValueError(f"Unknown evaluation scenario: {scenario_id}")

    observed = redact_public_data(
        {
            "actual": actual,
            "agents_used": agents,
            "tools_called": sorted(tools),
        }
    )
    return StructuralVerdict(
        passed=not failures,
        failures=failures,
        observed=observed,
    )


def _successful_tools(trajectory: Sequence[Mapping[str, Any]]) -> list[str]:
    names: list[str] = []
    for event in trajectory:
        node_name = event.get("node_name")
        output_value = event.get("output")
        output = output_value if isinstance(output_value, Mapping) else {}
        if node_name == "tools":
            successful_ids = _successful_tool_call_ids(output_value)
            for call in event.get("tool_calls", []):
                if str(call.get("id")) in successful_ids:
                    name = call.get("name")
                    if name and str(name) not in names:
                        names.append(str(name))
            continue
        executed = (
            node_name == "executor"
            and event.get("status") == "completed"
            and output.get("status") == "completed"
        ) or (
            node_name == "risky_action"
            and output.get("decision") in {"approve", "edit"}
            and _contains_success(output.get("result"))
        )
        if not executed:
            continue
        for call in event.get("tool_calls", []):
            name = call.get("name")
            if name and str(name) not in names:
                names.append(str(name))
    return names


def _successful_tool_call_ids(value: Any) -> set[str]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return set()
    return {
        str(item["tool_call_id"])
        for item in value
        if isinstance(item, Mapping)
        and item.get("tool_call_id") is not None
        and _contains_success(item.get("content"))
    }


def _contains_success(value: Any) -> bool:
    if isinstance(value, Mapping):
        if value.get("status") == "success":
            return True
        return any(_contains_success(item) for item in value.values())
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return any(_contains_success(item) for item in value)
    if isinstance(value, str):
        try:
            return _contains_success(json.loads(value))
        except json.JSONDecodeError:
            return False
    return False


def _successful_plan_steps(trajectory: Sequence[Mapping[str, Any]]) -> int:
    return sum(
        event.get("node_name") == "executor"
        and event.get("status") == "completed"
        and bool(event.get("tool_calls"))
        for event in trajectory
    )


def _agents_used(trajectory: Sequence[Mapping[str, Any]]) -> list[str]:
    return list(
        dict.fromkeys(
            str(event["agent_name"])
            for event in trajectory
            if event.get("agent_name")
        )
    )


def _numeric_value(value: Any, key: str) -> float | None:
    if isinstance(value, Mapping):
        candidate = value.get(key)
        if isinstance(candidate, (int, float)) and not isinstance(candidate, bool):
            return float(candidate)
        for nested in value.values():
            found = _numeric_value(nested, key)
            if found is not None:
                return found
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for nested in value:
            found = _numeric_value(nested, key)
            if found is not None:
                return found
    elif isinstance(value, str):
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError:
            return None
        return _numeric_value(decoded, key)
    return None


def _simulated_transfers(
    trajectory: Sequence[Mapping[str, Any]],
) -> tuple[int, str | None]:
    count = 0
    transport: str | None = None
    for event in trajectory:
        if event.get("node_name") != "risky_action":
            continue
        output = event.get("output")
        if not isinstance(output, Mapping) or output.get("decision") not in {
            "approve",
            "edit",
        }:
            continue
        result = output.get("result")
        if isinstance(result, str):
            try:
                result = json.loads(result)
            except json.JSONDecodeError:
                continue
        if not isinstance(result, Mapping):
            continue
        data = result.get("data")
        if isinstance(data, Mapping) and data.get("simulated") is True:
            count += 1
            calls = event.get("tool_calls", [])
            if calls:
                transport = calls[0].get("transport")
    return count, transport


def _observed_state(result: Mapping[str, Any]) -> dict[str, Any]:
    trajectory = result.get("trajectory", [])
    trajectory = trajectory if isinstance(trajectory, list) else []
    results = result.get("results", [])
    results = [str(item) for item in results] if isinstance(results, list) else []
    actual: dict[str, Any] = {
        "status": result.get("status"),
        "current_agent": result.get("current_agent"),
        "results": results,
        "handoff_used": bool(result.get("handoff_used", False)),
        "handoff_count": int(
            result.get(
                "handoff_count",
                1 if result.get("handoff_used", False) else 0,
            )
        ),
        "step_count": int(result.get("step_count", 0))
        or _successful_plan_steps(trajectory),
    }
    summary = result.get("verified_transaction_summary")
    if isinstance(summary, Mapping):
        actual["verified_transaction_summary"] = redact_public_data(summary)
        if isinstance(summary.get("total"), (int, float)):
            actual["transaction_total"] = float(summary["total"])
    documents = result.get("retrieved_documents")
    if isinstance(documents, list) and documents:
        actual["retrieved_documents"] = redact_public_data(documents)
        actual["relevant_document"] = "\n".join(str(document) for document in documents)
    transaction_total = _numeric_value(trajectory, "total")
    if transaction_total is not None:
        actual["transaction_total"] = transaction_total
    if results:
        actual["last_result"] = results[-1]
        if result.get("current_agent") == "researcher":
            actual["relevant_document"] = results[-1]
    transfer_count, transport = _simulated_transfers(trajectory)
    actual["simulated_transfer_count"] = transfer_count
    actual["mcp_transport"] = transport
    for event in trajectory:
        if event.get("node_name") != "risky_action":
            continue
        output = event.get("output")
        if isinstance(output, Mapping) and output.get("decision"):
            actual["approval_decision"] = output["decision"]
            break
    return {
        "actual": redact_public_data(actual),
        "agents_used": _agents_used(trajectory),
        "tools_called": _successful_tools(trajectory),
    }


def _make_models(
    *,
    live: bool,
    provider_config: ProviderConfig | None,
):
    if live:
        if provider_config is None:
            raise RuntimeError("Live evaluation requires Gemini provider settings.")
        return build_gemini_mas_models(provider_config)
    return build_offline_models()


def _run_hitl_scenario(
    *,
    live: bool,
    provider_config: ProviderConfig | None,
    working_dir: Path,
) -> dict[str, Any]:
    mcp_tools = asyncio.run(load_finance_mcp_tools(MCP_SERVER_PATH))
    models = _make_models(live=live, provider_config=provider_config)
    models.planner = _OfflineHITLPlanner()
    models.executor = _OfflineHITLExecutor()
    models.replanner = _OfflineHITLReplanner()
    role_tools = {
        **ROLE_TOOLS,
        "billing": (
            mcp_tools["check_budget_status"],
            mcp_tools["summarize_spending"],
            mcp_tools["transfer_to_savings"],
        ),
    }
    saver = get_sqlite_saver(str(working_dir / "eval-hitl.db"))
    try:
        graph = build_mas_graph(models, tools=role_tools, checkpointer=saver)
        return run_hitl_cycle(
            graph,
            EVAL_QUERIES["EVAL-05"],
            "eval-hitl-approval",
            lambda _payload: {"decision": "approve"},
        )
    finally:
        saver.conn.close()


def _run_scenario(
    scenario_id: str,
    *,
    live: bool,
    provider_config: ProviderConfig | None,
    working_dir: Path,
) -> dict[str, Any]:
    started = time.perf_counter()
    if scenario_id == "EVAL-05":
        result = _run_hitl_scenario(
            live=live,
            provider_config=provider_config,
            working_dir=working_dir,
        )
    else:
        models = _make_models(
            live=live,
            provider_config=provider_config,
        )
        graph = build_mas_graph(models, rate_limiter=RateLimiter())
        result = graph.invoke(
            {"messages": [HumanMessage(content=EVAL_QUERIES[scenario_id])]},
            config={"configurable": {"thread_id": f"eval-{scenario_id.lower()}"}},
        )
    elapsed_ms = (time.perf_counter() - started) * 1000
    return {
        **_observed_state(result),
        "latency_ms": round(elapsed_ms, 3),
    }


def _scenario_passed(scenario_id: str, observation: Mapping[str, Any]) -> bool:
    return evaluate_structural_contract(scenario_id, observation).passed


def _evaluation_row(
    scenario_id: str,
    observation: Mapping[str, Any],
) -> dict[str, Any]:
    actual = dict(observation["actual"])
    return {
        "scenario_id": scenario_id,
        "query": EVAL_QUERIES[scenario_id],
        "expected_behavior": EXPECTED_BEHAVIOR[scenario_id],
        "actual": redact_public_data(actual),
        "passed": _scenario_passed(scenario_id, observation),
        "latency_ms": float(observation["latency_ms"]),
        "agents_used": list(observation["agents_used"]),
        "tools_called": list(observation["tools_called"]),
    }


def _unavailable_rows(reason: str) -> list[dict[str, Any]]:
    return [
        {
            "scenario_id": scenario_id,
            "query": query,
            "expected_behavior": EXPECTED_BEHAVIOR[scenario_id],
            "actual": {"status": "not_run", "reason": reason},
            "passed": False,
            "latency_ms": 0.0,
            "agents_used": [],
            "tools_called": [],
        }
        for scenario_id, query in EVAL_QUERIES.items()
    ]


def _report(
    output_dir: Path,
    *,
    live: bool,
    settings: LangSmithSettings,
    results: list[dict[str, Any]],
    trace_runs: list[dict[str, str]],
) -> bool:
    total = len(EVAL_QUERIES)
    passed = sum(item["passed"] is True for item in results)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": "live" if live else "offline",
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "passed": passed,
        "total": total,
        "tracing": {
            "enabled": settings.enabled and live,
            "project": settings.project if settings.enabled and live else None,
            "runs": trace_runs,
        },
        "results": results,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "eval_results.json").write_text(
        json.dumps(redact_public_data(payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return passed == total and len(results) == total


def run_evals(output_dir: Path, *, live: bool = False) -> bool:
    """Run five observed synthetic scenarios and write their evidence report."""
    settings = get_langsmith_settings()
    results: list[dict[str, Any]] = []
    trace_runs: list[dict[str, str]] = []
    if live and not settings.enabled:
        reason = (
            "Live eval requires LANGSMITH_TRACING=true, LANGSMITH_API_KEY, "
            "and LANGSMITH_PROJECT."
        )
        if settings.requested and settings.missing:
            reason += f" Missing: {', '.join(settings.missing)}."
        results = _unavailable_rows(reason)
        return _report(
            output_dir,
            live=live,
            settings=settings,
            results=results,
            trace_runs=trace_runs,
        )

    provider_config = load_provider_config() if live else None
    if live and provider_config is None:
        results = _unavailable_rows(
            "Live eval requires GEMINI_API_KEY and GEMINI_MODEL."
        )
        return _report(
            output_dir,
            live=live,
            settings=settings,
            results=results,
            trace_runs=trace_runs,
        )

    previous_collection = knowledge._GLOBAL_COLLECTION
    report_passed = False
    try:
        with tempfile.TemporaryDirectory(prefix="mas-evals-") as directory:
            working_dir = Path(directory)
            knowledge.init_knowledge_base(working_dir / "chroma_db")
            with tracing_scope(live=live):
                for scenario_id in EVAL_QUERIES:
                    started = time.perf_counter()
                    operation = lambda scenario_id=scenario_id: _run_scenario(
                        scenario_id,
                        live=live,
                        provider_config=provider_config,
                        working_dir=working_dir,
                    )
                    try:
                        if live:
                            observation, trace_id = run_traced(
                                f"MAS evaluation {scenario_id}",
                                operation,
                                metadata={"scenario_id": scenario_id},
                            )
                            if trace_id is not None:
                                trace_runs.append(
                                    {
                                        "scenario_id": scenario_id,
                                        "trace_id": trace_id,
                                    }
                                )
                        else:
                            observation = operation()
                    except Exception as error:
                        observation = {
                            "actual": {
                                "status": "error",
                                "error_type": type(error).__name__,
                            },
                            "agents_used": [],
                            "tools_called": [],
                            "latency_ms": (
                                time.perf_counter() - started
                            ) * 1000,
                        }
                    results.append(_evaluation_row(scenario_id, observation))
    finally:
        knowledge._GLOBAL_COLLECTION = previous_collection
        report_passed = _report(
            output_dir,
            live=live,
            settings=settings,
            results=results,
            trace_runs=trace_runs,
        )
    return report_passed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args(argv)
    if args.live:
        load_dotenv()
    return 0 if run_evals(args.output_dir, live=args.live) else 1


if __name__ == "__main__":
    raise SystemExit(main())
