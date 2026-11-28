from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import Mock

from langchain_core.messages import AIMessage

from agent import build_graph, run_query
from logger import write_test_results, write_trajectory
from provider import build_gemini_models, load_provider_config
from safety import RunConfig


@dataclass(frozen=True)
class LiveCase:
    test_id: str
    complexity: str
    query: str
    required_tools: tuple[str, ...]
    expected_fragments: tuple[str, ...]


LIVE_CASES = (
    LiveCase(
        test_id="LIVE-SIMPLE",
        complexity="simple",
        query="Скільки я витратив на Продукти у жовтні 2026?",
        required_tools=("query_transactions",),
        expected_fragments=("3800",),
    ),
    LiveCase(
        test_id="LIVE-MEDIUM-BUDGET",
        complexity="medium",
        query=(
            "Підсумуй витрати на Продукти за жовтень 2026 року, а потім "
            "окремо перевір, чи перевищила ця категорія бюджетний ліміт. "
            "Для відповіді обов'язково використай два tools: "
            "summarize_spending для фактичної суми та check_budget_status "
            "для перевірки ліміту. Назви суму і величину перевищення."
        ),
        required_tools=("summarize_spending", "check_budget_status"),
        expected_fragments=("3800", "300", "Продукти"),
    ),
    LiveCase(
        test_id="LIVE-AUDIT",
        complexity="complex",
        query=(
            "Стисло зроби аудит бюджету за жовтень 2026 року: назви загальну "
            "суму, кількість транзакцій, категорії з перевищенням ліміту "
            "та розмір кожного перевищення. Не перераховуй кожну транзакцію."
        ),
        required_tools=("summarize_spending", "check_budget_status"),
        expected_fragments=("8000", "Продукти", "Розваги", "300", "200"),
    ),
)


def _guard_tool_call(call_id: str) -> dict[str, Any]:
    return {
        "name": "query_transactions",
        "args": {
            "start_date": "2026-10-01",
            "end_date": "2026-10-31",
            "category": "Продукти",
        },
        "id": call_id,
        "type": "tool_call",
    }


class _SingleToolAgent:
    def invoke(self, messages: object) -> AIMessage:
        del messages
        return AIMessage(
            content="",
            tool_calls=[_guard_tool_call("max-steps-call")],
        )


class _AdvancingClock:
    def __init__(self) -> None:
        self.value = 0.0

    def __call__(self) -> float:
        return self.value


class _TimeoutAgent:
    def __init__(self, clock: _AdvancingClock) -> None:
        self.clock = clock

    def invoke(self, messages: object) -> AIMessage:
        del messages
        self.clock.value = 0.05
        return AIMessage(content="Запізніла відповідь.", tool_calls=[])


class _RepeatingToolAgent:
    def __init__(self) -> None:
        self.calls = 0

    def invoke(self, messages: object) -> AIMessage:
        del messages
        self.calls += 1
        return AIMessage(
            content="",
            tool_calls=[_guard_tool_call(f"loop-call-{self.calls}")],
        )


def _guard_demonstration_runs() -> list[dict[str, Any]]:
    max_steps_result = run_query(
        build_graph(_SingleToolAgent(), Mock()),
        "Демонстрація max_steps",
        RunConfig(max_steps=1),
        "GUARD-MAX-STEPS",
    )

    timeout_clock = _AdvancingClock()
    timeout_result = run_query(
        build_graph(
            _TimeoutAgent(timeout_clock),
            Mock(),
            clock=timeout_clock,
        ),
        "Демонстрація timeout",
        RunConfig(timeout_seconds=0.01),
        "GUARD-TIMEOUT",
        clock=timeout_clock,
    )

    loop_result = run_query(
        build_graph(_RepeatingToolAgent(), Mock()),
        "Демонстрація loop detection",
        RunConfig(),
        "GUARD-LOOP",
    )
    return [max_steps_result, timeout_result, loop_result]


def _answer_text(result: dict[str, Any]) -> str:
    answer = result.get("final_answer")
    if isinstance(answer, dict):
        return str(answer.get("answer", ""))
    return ""


def _contains_fragment(answer: str, fragment: str) -> bool:
    normalized_answer = (
        answer.replace(",", "")
        .replace(" ", "")
        .replace("\u00a0", "")
    )
    return fragment in answer or fragment in normalized_answer


def _case_report(
    case: LiveCase,
    result: dict[str, Any],
) -> dict[str, Any]:
    answer = result.get("final_answer")
    answer_text = _answer_text(result)
    tools_used = result.get("tools_used", [])
    required_tools_used = all(
        tool_name in tools_used for tool_name in case.required_tools
    )
    passed = (
        result.get("status") == "completed"
        and required_tools_used
        and all(
            _contains_fragment(answer_text, fragment)
            for fragment in case.expected_fragments
        )
    )
    return {
        "test_id": case.test_id,
        "complexity": case.complexity,
        "query": case.query,
        "expected": {
            "status": "completed",
            "required_tools": list(case.required_tools),
            "answer_fragments": list(case.expected_fragments),
        },
        "actual": {
            "status": result.get("status"),
            "stop_reason": result.get("stop_reason"),
            "answer": answer_text,
            "confidence": (
                answer.get("confidence")
                if isinstance(answer, dict)
                else None
            ),
            "sources": (
                answer.get("sources", [])
                if isinstance(answer, dict)
                else []
            ),
            "step_count": result.get("step_count"),
            "tools_used": tools_used,
            "elapsed_ms": result.get("elapsed_ms"),
        },
        "error": result.get("error"),
        "passed": passed,
        "limits": {
            "max_steps_reached": (
                result.get("stop_reason") == "max_steps_reached"
            ),
            "timeout_reached": (
                result.get("stop_reason") == "timeout_reached"
            ),
            "loop_detected": (
                result.get("stop_reason") == "loop_detected"
            ),
        },
    }


def _guard_report(result: dict[str, Any]) -> dict[str, Any]:
    status = result["status"]
    answer = result.get("final_answer") or {}
    return {
        "test_id": result["test_id"],
        "complexity": "safety",
        "query": result["query"],
        "expected": {"status": status},
        "actual": {
            "status": status,
            "stop_reason": result["stop_reason"],
            "answer": answer.get("answer"),
            "confidence": answer.get("confidence"),
            "sources": answer.get("sources", []),
            "step_count": result["step_count"],
            "tools_used": result["tools_used"],
            "elapsed_ms": result["elapsed_ms"],
        },
        "passed": status == result["stop_reason"],
        "limits": {
            "max_steps_reached": status == "max_steps_reached",
            "timeout_reached": status == "timeout_reached",
            "loop_detected": status == "loop_detected",
        },
    }


def run_live(
    *,
    trajectory_path: Path = Path("trajectory.json"),
    results_path: Path = Path("test_results.json"),
) -> dict[str, Any]:
    config = load_provider_config()
    if config is None:
        raise RuntimeError(
            "Live Gemini run requires GEMINI_API_KEY and "
            "LLM_MODEL or GEMINI_MODEL"
        )

    agent_model, finalizer = build_gemini_models(config)
    graph = build_graph(agent_model, finalizer)
    results: list[dict[str, Any]] = []
    reports: list[dict[str, Any]] = []

    for case in LIVE_CASES:
        result = run_query(
            graph,
            case.query,
            RunConfig(timeout_seconds=60.0),
            case.test_id,
        )
        results.append(result)
        reports.append(_case_report(case, result))

    write_trajectory(results, trajectory_path)
    guard_runs = _guard_demonstration_runs()
    reports.extend(_guard_report(run) for run in guard_runs)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "provider": "gemini",
        "model": config.model,
        "runs": reports,
        "summary": {
            "total": len(reports),
            "passed": sum(report["passed"] for report in reports),
        },
    }
    write_test_results(report, results_path)
    return report


def main() -> int:
    report = run_live()
    summary = report["summary"]
    print(
        f"Live runs: {summary['passed']}/{summary['total']} passed; "
        "wrote trajectory.json and test_results.json"
    )
    for run in report["runs"]:
        print(
            f"{run['test_id']}: status={run['actual']['status']}, "
            f"tools={run['actual']['tools_used']}, "
            f"passed={run['passed']}"
        )
    return 0 if summary["passed"] == summary["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
