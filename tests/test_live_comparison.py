import asyncio
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("ag2")

from pydantic import SecretStr

import run_live
from evals import EVAL_QUERIES
from live_judge import JudgeResult
from observability import LangSmithSettings
from plan_execute import HITLDecision
from provider import ProviderConfig
from safety import GoogleRateLimitError


def _successful_observation(
    framework: str,
    scenario_id: str,
) -> dict[str, Any]:
    tool_by_scenario = {
        "EVAL-01": ["query_transactions"],
        "EVAL-02": ["check_budget_status", "summarize_spending"],
        "EVAL-03": ["search_knowledge"],
        "EVAL-04": ["query_transactions", "search_knowledge"],
        "EVAL-05": ["check_budget_status", "summarize_spending", "transfer_to_savings"],
    }
    return {
        "status": "completed",
        "passed": True,
        "agents_used": ["tech", "researcher"] if scenario_id == "EVAL-04" else [],
        "tools_called": tool_by_scenario[scenario_id],
        "latency_ms": 12.5,
        "input_tokens": None,
        "output_tokens": None,
        "usage_reason": "Scripted offline model did not report token usage.",
        "trace_id": None,
        "actual": {
            "status": "completed",
            "current_agent": (
                "researcher"
                if scenario_id in {"EVAL-03", "EVAL-04"}
                else "billing"
                if scenario_id == "EVAL-02"
                else "billing"
                if scenario_id == "EVAL-05"
                else "tech"
            ),
            "transaction_total": 3800.0
            if scenario_id in {"EVAL-01", "EVAL-04"}
            else None,
            "step_count": 2 if scenario_id == "EVAL-02" else 0,
            "handoff_used": scenario_id == "EVAL-04",
            "handoff_count": 1 if scenario_id == "EVAL-04" else 0,
            "simulated_transfer_count": 1 if scenario_id == "EVAL-05" else 0,
            "mcp_transport": "mcp_stdio" if scenario_id == "EVAL-05" else None,
            "relevant_document": (
                "The retrieved 50/30/20 rule."
                if scenario_id in {"EVAL-03", "EVAL-04"}
                else None
            ),
        },
        "answer": "A runtime answer.",
        "verified_facts": {},
        "retrieved_documents": (
            ["The retrieved 50/30/20 rule."]
            if scenario_id in {"EVAL-03", "EVAL-04"}
            else []
        ),
    }


def test_same_scenarios_are_run_for_both_frameworks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str, str]] = []

    def execute(framework: str, scenario_id: str, **kwargs: Any) -> dict[str, Any]:
        mode = kwargs["mode"]
        calls.append((framework, scenario_id, mode))
        return _successful_observation(framework, scenario_id)

    monkeypatch.setattr(run_live, "_execute_scenario", execute)

    exit_code = run_live.main(["--output-dir", str(tmp_path), "--mode", "offline"])

    report = json.loads((tmp_path / "comparison.json").read_text(encoding="utf-8"))
    expected = {
        (framework, scenario_id, "offline")
        for framework in ("langgraph", "ag2")
        for scenario_id in EVAL_QUERIES
    }
    assert exit_code == 0
    assert set(calls) == expected
    assert len(report["runs"]) == 2 * len(EVAL_QUERIES)
    assert {row["framework"] for row in report["runs"]} == {"langgraph", "ag2"}
    assert {row["mode"] for row in report["runs"]} == {"offline"}
    assert {row["model"] for row in report["runs"]} == {"scripted"}


def test_missing_usage_is_null_not_zero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def execute(_framework: str, _scenario_id: str, **_kwargs: Any) -> dict[str, Any]:
        return {
            "status": "completed",
            "passed": True,
            "agents_used": ["tech"],
            "tools_called": ["query_transactions"],
            "latency_ms": 4.0,
            "input_tokens": None,
            "output_tokens": None,
            "usage_reason": "Provider usage is unavailable.",
            "trace_id": None,
            "actual": {
                "status": "completed",
                "current_agent": "tech",
                "transaction_total": 3800.0,
            },
        }

    monkeypatch.setattr(run_live, "_execute_scenario", execute)

    exit_code = run_live.main(
        [
            "--output-dir",
            str(tmp_path),
            "--mode",
            "offline",
            "--scenario",
            "EVAL-01",
        ]
    )

    rows = json.loads(
        (tmp_path / "comparison.json").read_text(encoding="utf-8")
    )["runs"]
    assert exit_code == 0
    assert len(rows) == 2
    assert all(row["input_tokens"] is None for row in rows)
    assert all(row["output_tokens"] is None for row in rows)
    assert all(row["usage_reason"] for row in rows)


def test_row_requires_structural_and_judge_verdicts_for_natural_language_scenarios() -> None:
    observation = _successful_observation("langgraph", "EVAL-03")
    observation.update(
        judge_passed=True,
        judge_reason="Grounded in retrieved document.",
        judge_input_tokens=10,
        judge_output_tokens=5,
        judge_latency_ms=2.0,
        judge_trace_id="judge-trace",
        judge_evidence=["retrieved_documents[0]"],
    )

    row = run_live._row(
        "langgraph",
        "EVAL-03",
        "live",
        "gemini-test",
        observation,
    )

    assert row["structural_passed"] is True
    assert row["judge_passed"] is True
    assert row["passed"] is True
    assert row["judge_trace_id"] == "judge-trace"
    assert row["judge_evidence"] == ["retrieved_documents[0]"]


def test_live_success_requires_runtime_trace_when_tracing_is_enabled() -> None:
    observation = _successful_observation("langgraph", "EVAL-01")
    observation["trace_required"] = True

    without_trace = run_live._row(
        "langgraph",
        "EVAL-01",
        "live",
        "gemini-test",
        observation,
    )
    observation["trace_id"] = "runtime-trace"
    with_trace = run_live._row(
        "langgraph",
        "EVAL-01",
        "live",
        "gemini-test",
        observation,
    )

    assert without_trace["passed"] is False
    assert with_trace["passed"] is True


def test_offline_report_keeps_tracing_and_judge_disabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        run_live,
        "_execute_scenario",
        lambda framework, scenario_id, **_kwargs: _successful_observation(
            framework,
            scenario_id,
        ),
    )

    assert run_live.main(
        ["--output-dir", str(tmp_path), "--mode", "offline"]
    ) == 0
    report = json.loads((tmp_path / "comparison.json").read_text())

    assert report["tracing"]["enabled"] is False
    assert len(report["runs"]) == 10
    assert all(row["judge_passed"] is None for row in report["runs"])
    assert all(row["trace_id"] is None for row in report["runs"])


def test_judge_failure_keeps_runtime_observation_and_fails_row(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observation = _successful_observation("langgraph", "EVAL-03")

    def execute(_framework: str, _scenario_id: str, **_kwargs: Any) -> dict[str, Any]:
        return observation

    async def failed_judge(**_kwargs: Any) -> JudgeResult:
        return JudgeResult(
            verdict=None,
            latency_ms=3.0,
            trace_id="judge-trace",
            error="Judge provider error: timeout.",
            usage_reason="Judge provider call failed.",
        )

    monkeypatch.setattr(run_live, "_execute_scenario", execute)
    monkeypatch.setattr(run_live, "judge_answer", failed_judge)
    monkeypatch.setattr(
        run_live,
        "load_provider_config",
        lambda: ProviderConfig(
            model="gemini-test",
            api_key=SecretStr("not-used-by-the-stub"),
        ),
    )
    monkeypatch.setattr(
        run_live,
        "tracing_scope",
        lambda *, live: nullcontext(LangSmithSettings(live, False, None, ())),
    )

    exit_code = run_live.main(
        [
            "--output-dir",
            str(tmp_path),
            "--mode",
            "live",
            "--scenario",
            "EVAL-03",
        ]
    )

    row = json.loads((tmp_path / "comparison.json").read_text())["runs"][0]
    assert exit_code != 0
    assert row["status"] == "completed"
    assert row["structural_passed"] is True
    assert row["judge_passed"] is False
    assert row["judge_trace_id"] == "judge-trace"
    assert row["error"] == "Judge provider error: timeout."


def test_unexpected_judge_exception_keeps_runtime_row(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observation = _successful_observation("langgraph", "EVAL-03")

    monkeypatch.setattr(
        run_live,
        "_execute_scenario",
        lambda *_args, **_kwargs: observation,
    )

    async def broken_judge(**_kwargs: Any) -> JudgeResult:
        raise RuntimeError("judge transport exploded")

    monkeypatch.setattr(run_live, "judge_answer", broken_judge)
    monkeypatch.setattr(
        run_live,
        "load_provider_config",
        lambda: ProviderConfig(
            model="gemini-test",
            api_key=SecretStr("not-used-by-the-stub"),
        ),
    )
    monkeypatch.setattr(
        run_live,
        "tracing_scope",
        lambda *, live: nullcontext(LangSmithSettings(live, False, None, ())),
    )

    exit_code = run_live.main(
        [
            "--output-dir",
            str(tmp_path),
            "--mode",
            "live",
            "--scenario",
            "EVAL-03",
        ]
    )

    row = json.loads((tmp_path / "comparison.json").read_text())["runs"][0]
    assert exit_code != 0
    assert row["status"] == "completed"
    assert row["judge_passed"] is False
    assert "judge" in row["error"].lower()


def test_failed_run_is_kept_and_cli_exits_nonzero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def execute(
        framework: str,
        scenario_id: str,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        observation = _successful_observation(framework, scenario_id)
        if framework == "ag2" and scenario_id == "EVAL-01":
            observation.update(
                status="error",
                passed=False,
                error="MCP stdio call failed.",
            )
        return observation

    monkeypatch.setattr(run_live, "_execute_scenario", execute)

    exit_code = run_live.main(
        [
            "--output-dir",
            str(tmp_path),
            "--mode",
            "offline",
            "--scenario",
            "EVAL-01",
        ]
    )

    rows = json.loads(
        (tmp_path / "comparison.json").read_text(encoding="utf-8")
    )["runs"]
    failed = next(
        row
        for row in rows
        if row["framework"] == "ag2" and row["scenario_id"] == "EVAL-01"
    )
    assert exit_code != 0
    assert failed["status"] == "error"
    assert failed["passed"] is False
    assert failed["error"] == "MCP stdio call failed."


def test_unexpected_runtime_error_does_not_duplicate_report_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_row = run_live._row
    calls = 0

    def row_with_failure(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("unexpected runtime failure")
        return original_row(*args, **kwargs)

    monkeypatch.setattr(run_live, "_row", row_with_failure)
    exit_code = run_live.main(
        ["--output-dir", str(tmp_path), "--mode", "offline"]
    )

    report = json.loads((tmp_path / "comparison.json").read_text())
    keys = [(row["framework"], row["scenario_id"]) for row in report["runs"]]
    assert exit_code != 0
    assert len(keys) == 10
    assert len(set(keys)) == 10


def test_live_approval_gate_reuses_only_the_same_proposal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _prompt: "approve")
    gate = run_live._ApprovalGate(live=True)
    proposal = {
        "args": {
            "amount": 250.0,
            "destination_account": "Резерв",
            "reason": "Переказ після підтвердження",
        }
    }

    decision = gate.choose(proposal)

    assert decision is not None
    assert decision.decision == "approve"
    assert gate.choose(proposal) == decision
    with pytest.raises(RuntimeError, match="different transfer amounts"):
        gate.choose(
            {
                "args": {
                    **proposal["args"],
                    "amount": 150.0,
                }
            }
        )


def test_live_approval_gate_accepts_explicit_operator_decision_without_tty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    decision = HITLDecision(decision="approve")
    gate = run_live._ApprovalGate(live=True, decision=decision)

    assert gate.choose(
        {
            "args": {
                "amount": 250.0,
                "destination_account": "Резерв",
                "reason": "Переказ після підтвердження",
            }
        }
    ) == decision


def test_live_approval_gate_validates_explicit_edit_arguments() -> None:
    with pytest.raises(ValueError):
        run_live._ApprovalGate(
            live=True,
            decision=HITLDecision(
                decision="edit",
                args={"amount": 0.0, "destination_account": "", "reason": ""},
            ),
        )


def test_live_approval_gate_matches_complete_transfer_proposal() -> None:
    gate = run_live._ApprovalGate(
        live=True,
        decision=HITLDecision(decision="approve"),
    )
    proposal = {
        "args": {
            "amount": 250.0,
            "destination_account": "Резерв",
            "reason": "Перший reason",
        }
    }

    assert gate.choose(proposal) is not None
    with pytest.raises(RuntimeError, match="different transfer"):
        gate.choose(
            {
                "args": {
                    **proposal["args"],
                    "reason": "Інший reason",
                }
            }
        )


def test_live_approval_gate_accepts_known_reserve_account_alias() -> None:
    gate = run_live._ApprovalGate(
        live=True,
        decision=HITLDecision(decision="approve"),
    )
    decision = gate.choose(
        {
            "args": {
                "amount": 250.0,
                "destination_account": "Резерв",
                "reason": "Поповнення резерву",
            }
        }
    )

    assert decision is not None
    assert gate.choose(
        {
            "args": {
                "amount": 250.0,
                "destination_account": "Резервний рахунок",
                "reason": "Поповнення резерву",
            }
        }
    ) == decision


def test_live_cli_accepts_explicit_approval_before_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_decisions: list[HITLDecision | None] = []
    proposal = {
        "args": {
            "amount": 250.0,
            "destination_account": "Резерв",
            "reason": "Переказ після підтвердження",
        }
    }

    def execute(
        _framework: str,
        _scenario_id: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        gate = kwargs["approval_gate"]
        seen_decisions.append(gate.choose(proposal))
        return _successful_observation("langgraph", "EVAL-05")

    monkeypatch.setattr(run_live, "_execute_scenario", execute)
    monkeypatch.setattr(
        run_live,
        "load_provider_config",
        lambda: ProviderConfig(
            model="gemini-test",
            api_key=SecretStr("not-used-by-the-stub"),
        ),
    )
    monkeypatch.setattr(
        run_live,
        "tracing_scope",
        lambda *, live: nullcontext(LangSmithSettings(live, False, None, ())),
    )

    exit_code = run_live.main(
        [
            "--output-dir",
            str(tmp_path),
            "--mode",
            "live",
            "--scenario",
            "EVAL-05",
            "--hitl-decision",
            "approve",
        ]
    )

    assert exit_code == 0
    assert len(seen_decisions) == 2
    assert all(decision is not None and decision.decision == "approve" for decision in seen_decisions)


def test_live_cli_rejects_incomplete_edit_before_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False

    def execute(_framework: str, _scenario_id: str, **_kwargs: Any) -> dict[str, Any]:
        nonlocal called
        called = True
        return _successful_observation("langgraph", "EVAL-05")

    monkeypatch.setattr(run_live, "_execute_scenario", execute)

    with pytest.raises(SystemExit):
        run_live.main(
            [
                "--output-dir",
                str(tmp_path),
                "--mode",
                "live",
                "--scenario",
                "EVAL-05",
                "--hitl-decision",
                "edit",
                "--hitl-amount",
                "150",
            ]
        )

    assert called is False


def test_ag2_handoff_comparison_uses_the_final_researcher_role() -> None:
    observation = run_live._ag2_observation(
        type(
            "Result",
            (),
            {
                "events": [{"event": "handoff", "from": "tech", "to": "researcher"}],
                "status": "completed",
                "answer": "Відповідь researcher.",
                "verified_transaction_summary": {"total": 3800.0},
                "retrieved_documents": [
                    "Рекомендації щодо контролю витрат на продукти за правилом 50/30/20."
                ],
                "tools_called": ["query_transactions", "search_knowledge"],
                "agents_used": ["supervisor", "tech", "researcher"],
                "input_tokens": None,
                "output_tokens": None,
                "usage_reason": "Scripted.",
                "error": None,
            },
        )(),
        role="tech",
        scenario_id="EVAL-04",
        latency_ms=3.0,
    )

    assert observation["actual"]["current_agent"] == "researcher"
    assert observation["passed"] is True


def test_async_trace_can_redact_trace_output_without_changing_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import observability

    captured: list[Any] = []

    def fake_traceable(**_kwargs: Any):
        def decorate(function: Any):
            async def traced(*args: Any, **kwargs: Any) -> Any:
                output = await function(*args, **kwargs)
                captured.append(output)
                return output

            return traced

        return decorate

    monkeypatch.setattr(
        observability,
        "get_langsmith_settings",
        lambda: observability.LangSmithSettings(True, True, "test-project", ()),
    )
    monkeypatch.setattr(observability, "traceable", fake_traceable)
    monkeypatch.setattr(
        observability,
        "get_current_run_tree",
        lambda: SimpleNamespace(id="trace-id"),
    )
    raw_result = {
        "status": "completed",
        "answer": "Email user@example.com.",
    }

    async def operation() -> dict[str, str]:
        return raw_result

    result, trace_id = asyncio.run(
        observability.run_traced_async(
            "safe trace",
            operation,
            trace_output=lambda value: {
                "status": value["status"],
                "answer": "[EMAIL_REDACTED]",
            },
        )
    )

    assert result is raw_result
    assert captured == [
        {"status": "completed", "answer": "[EMAIL_REDACTED]"}
    ]
    assert trace_id == "trace-id"


def test_missing_framework_latency_is_measured_by_runner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        run_live,
        "_run_langgraph_scenario",
        lambda *_args, **_kwargs: {
            "status": "completed",
            "passed": True,
            "agents_used": ["tech"],
            "tools_called": ["query_transactions"],
            "latency_ms": None,
        },
    )

    observation = run_live._execute_scenario(
        "langgraph",
        "EVAL-01",
        mode="offline",
        provider_config=None,
        working_dir=tmp_path,
        approval_gate=run_live._ApprovalGate(live=False),
    )

    assert isinstance(observation["latency_ms"], float)
    assert observation["latency_ms"] > 0


def test_comparison_agents_list_contains_only_mas_roles() -> None:
    roles = run_live._mas_roles(
        ["input_guardrail", "supervisor", "tech", "handoff_supervisor"]
    )

    assert roles == ["supervisor", "tech"]


def test_ag2_role_prompts_require_specific_transaction_and_proposal_tools() -> None:
    import mas_ag2

    tech_prompt = mas_ag2.AG2_ROLE_PROMPTS["tech"]
    billing_prompt = mas_ag2.AG2_ROLE_PROMPTS["billing"]

    assert "query_transactions" in tech_prompt
    assert "конкретної категорії" in tech_prompt
    assert "summarize_spending" in tech_prompt
    assert "propose_transfer_to_savings" in billing_prompt


def test_live_runner_waits_one_minute_after_a_provider_429(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, bool]] = []
    waits: list[float] = []

    def execute(
        framework: str,
        scenario_id: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        warmup = bool(kwargs.get("warmup", False))
        calls.append((framework, warmup))
        if framework == "ag2" and warmup:
            return {
                "status": "error",
                "passed": False,
                "agents_used": ["supervisor"],
                "tools_called": [],
                "latency_ms": 1.0,
                "input_tokens": None,
                "output_tokens": None,
                "usage_reason": "No usage.",
                "trace_id": None,
                "error": "AG2 provider request failed (HTTP 429).",
            }
        return _successful_observation(framework, scenario_id)

    monkeypatch.setattr(run_live, "_execute_scenario", execute)
    monkeypatch.setattr(run_live.time, "sleep", waits.append)
    monkeypatch.setattr(run_live, "load_dotenv", lambda: None)
    monkeypatch.setattr(
        run_live,
        "load_provider_config",
        lambda: ProviderConfig(
            model="gemini-test",
            api_key=SecretStr("not-used-by-the-stub"),
        ),
    )
    monkeypatch.setattr(
        run_live,
        "tracing_scope",
        lambda *, live: nullcontext(
            LangSmithSettings(live, False, None, ())
        ),
    )
    monkeypatch.setattr(
        run_live.knowledge,
        "init_knowledge_base",
        lambda **_kwargs: None,
    )

    run_live.main(
        [
            "--output-dir",
            str(tmp_path),
            "--mode",
            "live",
            "--scenario",
            "EVAL-01",
        ]
    )

    assert calls == [
        ("langgraph", True),
        ("langgraph", False),
        ("ag2", True),
        ("ag2", False),
    ]
    assert waits == [60.0]


def test_live_hitl_scenario_cools_down_between_frameworks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, bool]] = []
    waits: list[float] = []

    def execute(
        framework: str,
        scenario_id: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        calls.append((framework, bool(kwargs.get("warmup"))))
        return _successful_observation(framework, scenario_id)

    monkeypatch.setattr(run_live, "_execute_scenario", execute)
    monkeypatch.setattr(run_live.time, "sleep", waits.append)
    monkeypatch.setattr(
        run_live,
        "load_provider_config",
        lambda: ProviderConfig(
            model="gemini-test",
            api_key=SecretStr("not-used-by-the-stub"),
        ),
    )
    monkeypatch.setattr(
        run_live,
        "tracing_scope",
        lambda *, live: nullcontext(LangSmithSettings(live, False, None, ())),
    )
    monkeypatch.setattr(
        run_live.knowledge,
        "init_knowledge_base",
        lambda **_kwargs: None,
    )

    run_live.main(
        [
            "--output-dir",
            str(tmp_path),
            "--mode",
            "live",
            "--scenario",
            "EVAL-05",
            "--hitl-decision",
            "approve",
        ]
    )

    assert calls == [("langgraph", False), ("ag2", False)]
    assert waits == [60.0]


def test_langgraph_rate_limit_exception_is_recorded_and_live_run_continues(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    waits: list[float] = []

    def execute(
        framework: str,
        scenario_id: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if framework == "langgraph" and kwargs.get("warmup"):
            raise GoogleRateLimitError("rate limited")
        return _successful_observation(framework, scenario_id)

    monkeypatch.setattr(run_live, "_execute_scenario", execute)
    monkeypatch.setattr(run_live.time, "sleep", waits.append)
    monkeypatch.setattr(run_live, "load_dotenv", lambda: None)
    monkeypatch.setattr(
        run_live,
        "load_provider_config",
        lambda: ProviderConfig(
            model="gemini-test",
            api_key=SecretStr("not-used-by-the-stub"),
        ),
    )
    monkeypatch.setattr(
        run_live,
        "tracing_scope",
        lambda *, live: nullcontext(
            LangSmithSettings(live, False, None, ())
        ),
    )
    monkeypatch.setattr(
        run_live.knowledge,
        "init_knowledge_base",
        lambda **_kwargs: None,
    )

    exit_code = run_live.main(
        [
            "--output-dir",
            str(tmp_path),
            "--mode",
            "live",
            "--scenario",
            "EVAL-01",
        ]
    )

    report = json.loads(
        (tmp_path / "comparison.json").read_text(encoding="utf-8")
    )
    assert exit_code != 0
    assert report["warmups"][0]["status"] == "error"
    assert "HTTP 429" in report["warmups"][0]["error"]
    assert waits == [60.0]


def test_daily_quota_error_does_not_schedule_transient_cooldown() -> None:
    error = GoogleRateLimitError(
        "429 RESOURCE_EXHAUSTED: GenerateRequestsPerDayPerProject-FreeTier "
        "quota exceeded; retry in 10h."
    )

    observation = run_live._error_observation(error)

    assert "quota" in observation["error"].lower()
    assert "HTTP 429" not in observation["error"]
