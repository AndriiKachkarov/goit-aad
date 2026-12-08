import json

import pytest
from pydantic import ValidationError

import tools
from tools import (
    CheckBudgetStatusInput,
    CompareCategoriesInput,
    QueryTransactionsInput,
    SummarizeSpendingInput,
    TransferToSavingsInput,
    check_budget_status,
    compare_categories,
    query_transactions,
    summarize_spending,
    transfer_to_savings,
)

OCTOBER = {"start_date": "2026-10-01", "end_date": "2026-10-31"}


def test_transactions_are_loaded_from_csv_fixture() -> None:
    assert tools.TRANSACTIONS_PATH.name == "transactions.csv"
    assert tools.TRANSACTIONS == tools._load_transactions(
        tools.TRANSACTIONS_PATH
    )
    assert len(tools.TRANSACTIONS) == 11


def test_budget_limits_are_loaded_from_json_fixture() -> None:
    assert tools.BUDGET_LIMITS_PATH.name == "budget_limits.json"
    assert tools.BUDGET_LIMITS == tools._load_budget_limits(
        tools.BUDGET_LIMITS_PATH
    )


def test_budget_limits_loader_rejects_non_positive_limit(tmp_path) -> None:
    path = tmp_path / "invalid-budget-limits.json"
    path.write_text('{"Продукти": 0}', encoding="utf-8")

    with pytest.raises(ValueError, match="бюджетні ліміти"):
        tools._load_budget_limits(path)


def test_transaction_loader_rejects_invalid_csv_row(tmp_path) -> None:
    path = tmp_path / "invalid-transactions.csv"
    path.write_text(
        "id,date,category,description,amount\n"
        "tx-invalid,not-a-date,Продукти,Супермаркет,1200\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="рядок 2"):
        tools._load_transactions(path)


def test_query_transactions_returns_product_total() -> None:
    result = json.loads(
        query_transactions.invoke({**OCTOBER, "category": "Продукти"})
    )
    data = result["data"]

    assert result["status"] == "success"
    assert data["total"] == 3800.0
    assert data["count"] == 3
    assert data["no_data"] is False


def test_query_transactions_rejects_reversed_dates() -> None:
    with pytest.raises(ValidationError, match="start_date"):
        QueryTransactionsInput(
            start_date="2026-11-01",
            end_date="2026-10-01",
        )


def test_summarize_spending_returns_october_total() -> None:
    result = json.loads(summarize_spending.invoke(OCTOBER))
    data = result["data"]

    assert result["status"] == "success"
    assert data["total"] == 8000.0
    assert data["by_category"]["Продукти"] == 3800.0
    assert data["no_data"] is False


def test_summarize_spending_rejects_empty_category() -> None:
    with pytest.raises(ValidationError, match="categories"):
        SummarizeSpendingInput(**OCTOBER, categories=[" "])


@pytest.mark.parametrize("categories", ["Продукти", [1], []])
def test_summarize_spending_rejects_invalid_category_lists(
    categories: object,
) -> None:
    with pytest.raises(ValidationError, match="categories"):
        SummarizeSpendingInput(**OCTOBER, categories=categories)


def test_compare_categories_returns_difference() -> None:
    result = json.loads(
        compare_categories.invoke(
            {
                **OCTOBER,
                "category_a": "Продукти",
                "category_b": "Транспорт",
            }
        )
    )
    data = result["data"]

    assert result["status"] == "success"
    assert data["difference"] == 2800.0
    assert data["category_a"]["total"] == 3800.0
    assert data["category_b"]["total"] == 1000.0


def test_compare_categories_rejects_empty_category() -> None:
    with pytest.raises(ValidationError, match="категор"):
        CompareCategoriesInput(
            **OCTOBER,
            category_a=" ",
            category_b="Транспорт",
        )


def test_check_budget_status_reports_product_overage() -> None:
    result = json.loads(check_budget_status.invoke({"month": "2026-10"}))
    data = result["data"]
    products = next(item for item in data["categories"] if item["category"] == "Продукти")

    assert result["status"] == "success"
    assert products["difference"] == 300.0
    assert products["exceeded"] is True
    assert data["no_data"] is False


def test_check_budget_status_rejects_invalid_month() -> None:
    with pytest.raises(ValidationError, match="YYYY-MM"):
        CheckBudgetStatusInput(month="2026-13")


def test_check_budget_status_rejects_single_digit_month() -> None:
    with pytest.raises(ValidationError, match="YYYY-MM"):
        CheckBudgetStatusInput(month="2026-1")


@pytest.mark.parametrize("categories", ["Продукти", [1], []])
def test_check_budget_status_rejects_invalid_category_lists(
    categories: object,
) -> None:
    with pytest.raises(ValidationError, match="categories"):
        CheckBudgetStatusInput(month="2026-10", categories=categories)


def test_query_transactions_marks_unknown_category_as_no_data() -> None:
    result = json.loads(
        query_transactions.invoke({**OCTOBER, "category": "Невідома категорія"})
    )
    data = result["data"]

    assert result["status"] == "success"
    assert data["total"] == 0.0
    assert data["transactions"] == []
    assert data["no_data"] is True


def test_transfer_to_savings_returns_success() -> None:
    result = json.loads(
        transfer_to_savings.invoke(
            {
                "amount": 2500.0,
                "destination_account": "Скарбничка / Резервний фонд",
                "reason": "Заощадження залишку бюджету за жовтень",
            }
        )
    )

    assert result["status"] == "success"
    assert result["data"]["amount"] == 2500.0
    assert "transaction_id" in result["data"]
    assert result["data"]["destination_account"] == "Скарбничка / Резервний фонд"


def test_transfer_to_savings_rejects_invalid_input() -> None:
    with pytest.raises(ValidationError):
        TransferToSavingsInput(amount=-100, destination_account="Резерв", reason="Тест")
    with pytest.raises(ValidationError):
        TransferToSavingsInput(amount=100, destination_account="   ", reason="Тест")
    with pytest.raises(ValidationError):
        TransferToSavingsInput(amount=100, destination_account="Резерв", reason="")


def test_domain_tool_returns_standard_success_envelope() -> None:
    payload = json.loads(query_transactions.invoke(OCTOBER))

    assert payload["status"] == "success"
    assert payload["data"]["total"] == 8000.0
    assert payload["data"]["count"] == 9


def test_rag_tool_rejects_empty_query() -> None:
    from knowledge import SearchKnowledgeInput

    with pytest.raises(ValidationError, match="query"):
        SearchKnowledgeInput(query=" ")
