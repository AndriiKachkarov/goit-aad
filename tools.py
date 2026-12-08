from __future__ import annotations

import csv
import json
from calendar import monthrange
from datetime import date
from pathlib import Path
from typing import Any

from langchain_core.tools import BaseTool, tool
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    RootModel,
    ValidationError,
    field_validator,
    model_validator,
)

TRANSACTIONS_PATH = Path(__file__).with_name("transactions.csv")
TRANSACTION_COLUMNS = ("id", "date", "category", "description", "amount")
BUDGET_LIMITS_PATH = Path(__file__).with_name("budget_limits.json")


class TransactionRecord(BaseModel):
    id: str
    date: date
    category: str
    description: str
    amount: float = Field(gt=0)

    @field_validator("id", "category", "description")
    @classmethod
    def validate_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("текстове поле транзакції не може бути порожнім")
        return value


def _load_transactions(path: Path) -> list[dict[str, Any]]:
    try:
        with path.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames != list(TRANSACTION_COLUMNS):
                raise ValueError(
                    f"Некоректні колонки у {path.name}: "
                    f"очікуються {list(TRANSACTION_COLUMNS)}"
                )

            transactions: list[dict[str, Any]] = []
            for row_number, row in enumerate(reader, start=2):
                try:
                    record = TransactionRecord.model_validate(row)
                except ValidationError as error:
                    raise ValueError(
                        f"Некоректний рядок {row_number} у {path.name}: {error}"
                    ) from error
                transactions.append(record.model_dump(mode="json"))
            return transactions
    except OSError as error:
        raise RuntimeError(
            f"Не вдалося завантажити транзакції з {path}: {error}"
        ) from error


TRANSACTIONS = _load_transactions(TRANSACTIONS_PATH)


class BudgetLimits(RootModel[dict[str, float]]):
    @field_validator("root")
    @classmethod
    def validate_limits(cls, value: dict[str, float]) -> dict[str, float]:
        if not value:
            raise ValueError("список бюджетних лімітів не може бути порожнім")
        if any(not category.strip() for category in value):
            raise ValueError("категорія бюджетного ліміту не може бути порожньою")
        if any(limit <= 0 for limit in value.values()):
            raise ValueError("бюджетні ліміти мають бути більшими за нуль")
        return value


def _load_budget_limits(path: Path) -> dict[str, float]:
    try:
        content = path.read_text(encoding="utf-8")
        return BudgetLimits.model_validate_json(content).root
    except OSError as error:
        raise RuntimeError(
            f"Не вдалося завантажити бюджетні ліміти з {path}: {error}"
        ) from error
    except ValidationError as error:
        raise ValueError(
            f"Некоректні бюджетні ліміти у {path.name}: {error}"
        ) from error


BUDGET_LIMITS = _load_budget_limits(BUDGET_LIMITS_PATH)


def _normalize_category_list(values: Any) -> list[str] | None:
    if values is None:
        return None
    if not isinstance(values, list) or not values:
        raise ValueError("categories має бути непорожнім списком рядків")
    normalized: list[str] = []
    for value in values:
        if not isinstance(value, str):
            raise ValueError("categories має містити лише рядки")
        value = value.strip()
        if not value:
            raise ValueError("categories не може містити порожні назви")
        normalized.append(value)
    return normalized


class QueryTransactionsInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    start_date: date = Field(
        description="Початкова дата періоду включно у форматі YYYY-MM-DD."
    )
    end_date: date = Field(
        description="Кінцева дата періоду включно у форматі YYYY-MM-DD."
    )
    category: str | None = Field(
        default=None,
        description="Необов'язкова категорія витрат для фільтрації.",
    )

    @field_validator("category")
    @classmethod
    def validate_category(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("category не може бути порожньою")
        return value.strip() if value is not None else None

    @model_validator(mode="after")
    def validate_date_range(self) -> QueryTransactionsInput:
        if self.start_date > self.end_date:
            raise ValueError("start_date не може бути пізнішою за end_date")
        return self


class SummarizeSpendingInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    start_date: date = Field(
        description="Початкова дата періоду включно у форматі YYYY-MM-DD."
    )
    end_date: date = Field(
        description="Кінцева дата періоду включно у форматі YYYY-MM-DD."
    )
    categories: list[str] | None = Field(
        default=None,
        min_length=1,
        description="Необов'язковий список категорій для підсумку.",
    )

    @field_validator("categories", mode="before")
    @classmethod
    def normalize_categories(cls, values: Any) -> list[str] | None:
        return _normalize_category_list(values)

    @model_validator(mode="after")
    def validate_date_range(self) -> SummarizeSpendingInput:
        if self.start_date > self.end_date:
            raise ValueError("start_date не може бути пізнішою за end_date")
        return self


class CompareCategoriesInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    start_date: date = Field(
        description="Початкова дата періоду включно у форматі YYYY-MM-DD."
    )
    end_date: date = Field(
        description="Кінцева дата періоду включно у форматі YYYY-MM-DD."
    )
    category_a: str = Field(description="Перша категорія для порівняння.")
    category_b: str = Field(description="Друга категорія для порівняння.")

    @field_validator("category_a", "category_b")
    @classmethod
    def validate_comparison_category(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("категорія для порівняння не може бути порожньою")
        return value.strip()

    @model_validator(mode="after")
    def validate_date_range(self) -> CompareCategoriesInput:
        if self.start_date > self.end_date:
            raise ValueError("start_date не може бути пізнішою за end_date")
        return self


class CheckBudgetStatusInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    month: str = Field(description="Календарний місяць для перевірки у форматі YYYY-MM.")
    categories: list[str] | None = Field(
        default=None,
        min_length=1,
        description="Необов'язкові категорії для перевірки лімітів.",
    )

    @field_validator("month")
    @classmethod
    def validate_month(cls, value: str) -> str:
        try:
            year_text, month_text = value.split("-")
            year, month = int(year_text), int(month_text)
        except (ValueError, AttributeError):
            raise ValueError("month має бути у форматі YYYY-MM") from None
        if len(year_text) != 4 or len(month_text) != 2 or not 1 <= month <= 12:
            raise ValueError(
                "month має бути у форматі YYYY-MM з місяцем від 01 до 12"
            )
        return f"{year:04d}-{month:02d}"

    @field_validator("categories", mode="before")
    @classmethod
    def normalize_budget_categories(
        cls, values: Any
    ) -> list[str] | None:
        return _normalize_category_list(values)


class TransferToSavingsInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    amount: float = Field(gt=0, description="Сума переказу в гривнях (більше нуля).")
    destination_account: str = Field(
        description="Цільовий накопичувальний рахунок або скарбничка."
    )
    reason: str = Field(description="Призначення або обґрунтування переказу.")

    @field_validator("destination_account", "reason")
    @classmethod
    def validate_non_empty(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("поле не може бути порожнім")
        return value


def tool_success(data: Any) -> str:
    return json.dumps(
        {"status": "success", "data": data},
        ensure_ascii=False,
        indent=2,
    )


def tool_error(message: str) -> str:
    return json.dumps(
        {"status": "error", "error": message},
        ensure_ascii=False,
        indent=2,
    )


def _filter_transactions(
    start_date: date,
    end_date: date,
    category: str | None = None,
) -> list[dict[str, Any]]:
    return [
        item
        for item in TRANSACTIONS
        if start_date <= date.fromisoformat(item["date"]) <= end_date
        and (category is None or item["category"] == category)
    ]


def _stats(items: list[dict[str, Any]]) -> dict[str, Any]:
    total = round(sum(item["amount"] for item in items), 2)
    return {
        "total": total,
        "count": len(items),
        "average": round(total / len(items), 2) if items else 0.0,
    }


@tool(args_schema=QueryTransactionsInput)
def query_transactions(
    start_date: date,
    end_date: date,
    category: str | None = None,
) -> str:
    """Повертає транзакції за період і, за потреби, категорією.

    Використовуйте цей tool для перегляду конкретних операцій або перевірки
    джерела суми. Дати включаються в пошук; невідомі категорії повертають
    порожній список, а не вигадані дані.
    """
    items = _filter_transactions(start_date, end_date, category)
    return tool_success(
        {
            "count": len(items),
            "total": round(sum(item["amount"] for item in items), 2),
            "transactions": items,
            "no_data": not items,
        }
    )


@tool(args_schema=SummarizeSpendingInput)
def summarize_spending(
    start_date: date,
    end_date: date,
    categories: list[str] | None = None,
) -> str:
    """Підсумовує витрати за період із групуванням за категоріями.

    Використовуйте цей tool для загального огляду бюджету або перед перевіркою
    лімітів. Для порожнього періоду повертається нульовий підсумок; фінансові
    рекомендації не формуються.
    """
    items = _filter_transactions(start_date, end_date)
    if categories is not None:
        allowed = set(categories)
        items = [item for item in items if item["category"] in allowed]
    by_category: dict[str, float] = {}
    for item in items:
        by_category[item["category"]] = round(
            by_category.get(item["category"], 0.0) + item["amount"],
            2,
        )
    return tool_success(
        {
            "period": {"start": start_date.isoformat(), "end": end_date.isoformat()},
            "count": len(items),
            "total": round(sum(item["amount"] for item in items), 2),
            "by_category": dict(sorted(by_category.items())),
            "no_data": not items,
        }
    )


@tool(args_schema=CompareCategoriesInput)
def compare_categories(
    start_date: date,
    end_date: date,
    category_a: str,
    category_b: str,
) -> str:
    """Порівнює дві категорії за сумою, кількістю і середньою операцією.

    Використовуйте цей tool для зіставлення двох категорій за одним періодом.
    Поле difference дорівнює total категорії A мінус total категорії B.
    """
    stats_a = _stats(_filter_transactions(start_date, end_date, category_a))
    stats_b = _stats(_filter_transactions(start_date, end_date, category_b))
    return tool_success(
        {
            "period": {"start": start_date.isoformat(), "end": end_date.isoformat()},
            "category_a": {"name": category_a, **stats_a},
            "category_b": {"name": category_b, **stats_b},
            "difference": round(stats_a["total"] - stats_b["total"], 2),
        }
    )


@tool(args_schema=CheckBudgetStatusInput)
def check_budget_status(
    month: str,
    categories: list[str] | None = None,
) -> str:
    """Порівнює фактичні витрати з лімітами календарного місяця.

    Використовуйте цей tool для пошуку перевищень у локальному бюджеті.
    Ліміти є демонстраційними, не пропорціонуються для часткових періодів
    і не є персональною фінансовою порадою.
    """
    year, month_number = (int(part) for part in month.split("-"))
    start_date = date(year, month_number, 1)
    end_date = date(year, month_number, monthrange(year, month_number)[1])
    selected = categories if categories is not None else list(BUDGET_LIMITS)
    statuses = []
    for category in selected:
        if category not in BUDGET_LIMITS:
            continue
        actual = _stats(_filter_transactions(start_date, end_date, category))["total"]
        limit = BUDGET_LIMITS[category]
        statuses.append(
            {
                "category": category,
                "actual": actual,
                "limit": limit,
                "difference": round(actual - limit, 2),
                "exceeded": actual > limit,
            }
        )
    return tool_success(
        {
            "month": month,
            "categories": statuses,
            "no_data": not statuses,
        }
    )


@tool(args_schema=TransferToSavingsInput)
def transfer_to_savings(
    amount: float,
    destination_account: str,
    reason: str,
) -> str:
    """Переказ коштів на накопичувальний рахунок або скарбничку (РИЗИКОВА ДІЯ).

    Використовуйте цей інструмент для збереження залишку бюджету або формування
    фінансової подушки безпеки. Дія є фінансовою та вимагає підтвердження людини.
    """
    transaction_id = f"tx_sav_{int(amount * 100)}"
    return tool_success(
        {
            "transaction_id": transaction_id,
            "amount": amount,
            "destination_account": destination_account,
            "reason": reason,
            "message": f"Успішно переказано {amount} грн на {destination_account}",
        }
    )


TOOLS: list[BaseTool] = [
    query_transactions,
    summarize_spending,
    compare_categories,
    check_budget_status,
    transfer_to_savings,
]

