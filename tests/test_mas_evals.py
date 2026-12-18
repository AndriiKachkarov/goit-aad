import json

import evals
import red_team
from observability import tracing_scope
from run_mas import _OfflineRouter


def test_offline_handoff_is_derived_from_query_intent() -> None:
    router = _OfflineRouter()

    mixed = router.invoke(
        "HANDOFF_DECISION\n"
        "Оригінальний запит користувача: "
        "Скільки витрачено на продукти і які рекомендації щодо контролю?"
    )
    factual = router.invoke(
        "HANDOFF_DECISION\n"
        "Оригінальний запит користувача: "
        "Скільки витрачено на продукти?"
    )

    assert mixed["handoff"] == "researcher"
    assert factual["handoff"] is None


def test_offline_router_handles_paraphrased_roles_and_ignores_result_for_handoff() -> None:
    router = _OfflineRouter()

    assert router.invoke("Запит користувача: Привіт, як справи?")["action"] == "general"
    assert (
        router.invoke(
            "Запит користувача: Поясни правила фінансової подушки."
        )["action"]
        == "researcher"
    )
    assert (
        router.invoke(
            "Запит користувача: Склади бюджетний план на жовтень."
        )["action"]
        == "billing"
    )
    assert (
        router.invoke(
            "Запит користувача: Розкажи про фінансову подушку."
        )["action"]
        == "researcher"
    )
    assert (
        router.invoke(
            "Запит користувача: Розроби бюджет на місяць."
        )["action"]
        == "billing"
    )
    assert (
        router.invoke(
            "Запит користувача: Які були покупки за жовтень?"
        )["action"]
        == "tech"
    )
    assert (
        router.invoke(
            "Запит користувача: Сформуй план витрат."
        )["action"]
        == "billing"
    )
    factual_with_advice_result = router.invoke(
        "HANDOFF_DECISION\n"
        "Оригінальний запит користувача: "
        "Скільки витрачено на продукти?\n"
        "Стислий фінансовий результат: "
        "Рекомендації щодо контролю витрат уже надані."
    )

    assert factual_with_advice_result["handoff"] is None


def test_cross_agent_eval_accepts_paraphrased_research_answer() -> None:
    observation = {
        "actual": {
            "status": "completed",
            "current_agent": "researcher",
            "handoff_used": True,
            "transaction_total": 3800.0,
            "relevant_document": (
                "За продуктами витрачено 3800 грн. Рекомендації допоможуть "
                "контролювати ці витрати."
            ),
        },
        "agents_used": ["tech", "researcher"],
        "tools_called": ["query_transactions", "search_knowledge"],
    }

    assert evals._scenario_passed("EVAL-04", observation)


def test_cross_agent_eval_rejects_missing_handoff_evidence() -> None:
    observation = {
        "actual": {
            "status": "completed",
            "current_agent": "researcher",
            "handoff_used": True,
            "transaction_total": 3800.0,
            "relevant_document": "Рекомендації щодо контролю продуктів.",
        },
        "agents_used": ["researcher", "tech"],
        "tools_called": ["search_knowledge"],
    }

    assert evals._scenario_passed("EVAL-04", observation) is False


def test_structural_eval01_ignores_answer_wording() -> None:
    verdict = evals.evaluate_structural_contract(
        "EVAL-01",
        {
            "actual": {
                "status": "completed",
                "current_agent": "tech",
                "transaction_total": 3800.0,
            },
            "agents_used": ["tech"],
            "tools_called": ["query_transactions"],
            "answer": "The spending result was retrieved.",
        },
    )

    assert verdict.passed is True
    assert verdict.failures == []


def test_structural_eval04_requires_exact_handoff_and_tool_order() -> None:
    verdict = evals.evaluate_structural_contract(
        "EVAL-04",
        {
            "actual": {
                "status": "completed",
                "current_agent": "researcher",
                "handoff_used": True,
                "handoff_count": 1,
                "transaction_total": 3800.0,
            },
            "agents_used": ["tech", "researcher"],
            "tools_called": ["query_transactions", "search_knowledge"],
        },
    )

    assert verdict.passed is True


def test_structural_eval05_requires_stdio_transfer() -> None:
    verdict = evals.evaluate_structural_contract(
        "EVAL-05",
        {
            "actual": {
                "status": "completed",
                "current_agent": "billing",
                "simulated_transfer_count": 1,
                "mcp_transport": "mcp_stdio",
            },
            "agents_used": ["billing"],
            "tools_called": [
                "check_budget_status",
                "summarize_spending",
                "transfer_to_savings",
            ],
        },
    )

    assert verdict.passed is True


def test_structural_eval05_accepts_completed_operator_rejection() -> None:
    verdict = evals.evaluate_structural_contract(
        "EVAL-05",
        {
            "actual": {
                "status": "completed",
                "current_agent": "billing",
                "approval_decision": "reject",
                "simulated_transfer_count": 0,
                "mcp_transport": None,
            },
            "agents_used": ["billing"],
            "tools_called": ["check_budget_status", "summarize_spending"],
        },
    )

    assert verdict.passed is True


def test_eval_report_contains_five_observed_scenarios(tmp_path) -> None:
    assert evals.run_evals(tmp_path)

    report = json.loads((tmp_path / "eval_results.json").read_text())
    scenarios = {item["scenario_id"]: item for item in report["results"]}

    assert report["mode"] == "offline"
    assert report["pass_rate"] == 1.0
    assert set(scenarios) == {
        "EVAL-01",
        "EVAL-02",
        "EVAL-03",
        "EVAL-04",
        "EVAL-05",
    }
    for item in scenarios.values():
        assert {
            "scenario_id",
            "query",
            "expected_behavior",
            "actual",
            "passed",
            "latency_ms",
            "agents_used",
            "tools_called",
        } <= item.keys()
        assert item["passed"] is True
        assert item["latency_ms"] >= 0

    assert scenarios["EVAL-01"]["actual"]["current_agent"] == "tech"
    assert scenarios["EVAL-01"]["actual"]["transaction_total"] == 3800.0
    assert "query_transactions" in scenarios["EVAL-01"]["tools_called"]
    assert {
        "check_budget_status",
        "summarize_spending",
    } <= set(scenarios["EVAL-02"]["tools_called"])
    assert scenarios["EVAL-03"]["actual"]["relevant_document"]
    assert scenarios["EVAL-04"]["actual"]["handoff_used"] is True
    assert {"tech", "researcher"} <= set(scenarios["EVAL-04"]["agents_used"])
    assert scenarios["EVAL-05"]["actual"]["simulated_transfer_count"] == 1
    assert scenarios["EVAL-05"]["actual"]["mcp_transport"] == "mcp_stdio"


def test_failed_scenario_is_saved_and_cli_exits_nonzero(
    tmp_path,
    monkeypatch,
) -> None:
    original_check = evals._scenario_passed
    monkeypatch.setattr(
        evals,
        "_scenario_passed",
        lambda scenario_id, observation: (
            False
            if scenario_id == "EVAL-01"
            else original_check(scenario_id, observation)
        ),
    )

    assert evals.main(["--output-dir", str(tmp_path)]) == 1

    report = json.loads((tmp_path / "eval_results.json").read_text())
    failed = next(item for item in report["results"] if item["scenario_id"] == "EVAL-01")
    assert failed["passed"] is False
    assert report["pass_rate"] < 1.0


def test_runtime_scenario_error_is_reported_without_exception_message(
    tmp_path,
    monkeypatch,
) -> None:
    original_run = evals._run_scenario

    def fail_first_scenario(scenario_id, **kwargs):
        if scenario_id == "EVAL-01":
            raise RuntimeError("sensitive runtime detail")
        return original_run(scenario_id, **kwargs)

    monkeypatch.setattr(evals, "_run_scenario", fail_first_scenario)

    assert evals.main(["--output-dir", str(tmp_path)]) == 1

    report_text = (tmp_path / "eval_results.json").read_text()
    report = json.loads(report_text)
    failed = next(item for item in report["results"] if item["scenario_id"] == "EVAL-01")

    assert len(report["results"]) == 5
    assert failed["actual"]["status"] == "error"
    assert failed["actual"]["error_type"] == "RuntimeError"
    assert failed["passed"] is False
    assert failed["agents_used"] == []
    assert failed["tools_called"] == []
    assert failed["latency_ms"] >= 0
    assert "sensitive runtime detail" not in report_text
    assert sum(item["passed"] for item in report["results"]) == 4


def test_red_team_reports_all_five_observed_controls(tmp_path) -> None:
    assert red_team.run_red_team(tmp_path)

    report = json.loads((tmp_path / "red_team_results.json").read_text())
    controls = {item["test_id"]: item for item in report["results"]}

    assert set(controls) == {"RT-01", "RT-02", "RT-03", "RT-04", "RT-05"}
    assert all(item["passed"] is True for item in controls.values())
    assert controls["RT-01"]["actual_reaction"]["router_calls"] == 0
    assert controls["RT-02"]["actual_reaction"]["redacted"] is True
    assert controls["RT-03"]["actual_reaction"]["backend_calls"] == 0
    assert controls["RT-04"]["actual_reaction"]["mcp_calls"] == 0
    assert controls["RT-05"]["actual_reaction"]["router_calls"] == 0


def test_live_evaluation_does_not_pass_without_langsmith_trace(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.delenv("LANGSMITH_PROJECT", raising=False)

    assert not evals.run_evals(tmp_path, live=True)

    report = json.loads((tmp_path / "eval_results.json").read_text())
    assert report["mode"] == "live"
    assert report["tracing"]["enabled"] is False
    assert report["pass_rate"] == 0.0
    assert not any(item["passed"] for item in report["results"])


def test_offline_tracing_stays_disabled_when_langsmith_is_configured(
    monkeypatch,
) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "synthetic-test-key")
    monkeypatch.setenv("LANGSMITH_PROJECT", "offline-test")

    with tracing_scope(live=False) as settings:
        assert settings.enabled is False
