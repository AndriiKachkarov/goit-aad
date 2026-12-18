"""MCP-сервер для синтетичних даних персональних фінансів."""

from __future__ import annotations

import json
from datetime import date
from typing import TypeVar

from langchain_core.tools import BaseTool
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, ValidationError

from tools_legacy import (
    CheckBudgetStatusInput,
    QueryTransactionsInput,
    SummarizeSpendingInput,
    TransferToSavingsInput,
)
from tools_legacy import (
    check_budget_status as check_budget_status_tool,
)
from tools_legacy import (
    query_transactions as query_transactions_tool,
)
from tools_legacy import (
    summarize_spending as summarize_spending_tool,
)
from tools_legacy import (
    transfer_to_savings as transfer_to_savings_tool,
)

mcp = MCPServer(
    "personal-finance",
    instructions=(
        "Інструменти працюють лише із синтетичними локальними фінансовими "
        "даними. Переказ коштів є симуляцією."
    ),
)

InputModel = TypeVar("InputModel", bound=BaseModel)


def _invoke_domain_tool(
    schema: type[InputModel],
    domain_tool: BaseTool,
    arguments: dict[str, object],
) -> str:
    """Валідовує вхід і делегує обчислення наявному доменному tool."""
    try:
        validated = schema.model_validate(arguments)
    except ValidationError as error:
        details = error.errors(include_input=False, include_context=False)
        raise ToolError("; ".join(detail["msg"] for detail in details)) from error
    return domain_tool.invoke(validated.model_dump(mode="json", exclude_none=True))


@mcp.tool()
def query_transactions(
    start_date: date,
    end_date: date,
    category: str | None = None,
) -> str:
    """Повертає синтетичні транзакції за включним періодом та категорією.

    Дати мають бути у форматі YYYY-MM-DD. Якщо категорію не вказано,
    результат містить усі транзакції у періоді. Помилковий інтервал
    або некоректна категорія відхиляються схемою доменного tool.
    """
    return _invoke_domain_tool(
        QueryTransactionsInput,
        query_transactions_tool,
        {
            "start_date": start_date,
            "end_date": end_date,
            "category": category,
        },
    )


@mcp.tool()
def summarize_spending(
    start_date: date,
    end_date: date,
    categories: list[str] | None = None,
) -> str:
    """Підсумовує синтетичні витрати і суми за категоріями за період."""
    return _invoke_domain_tool(
        SummarizeSpendingInput,
        summarize_spending_tool,
        {
            "start_date": start_date,
            "end_date": end_date,
            "categories": categories,
        },
    )


@mcp.tool()
def check_budget_status(
    month: str,
    categories: list[str] | None = None,
) -> str:
    """Перевіряє фактичні витрати відносно демонстраційних лімітів місяця."""
    return _invoke_domain_tool(
        CheckBudgetStatusInput,
        check_budget_status_tool,
        {"month": month, "categories": categories},
    )


@mcp.tool()
def transfer_to_savings(
    amount: float,
    destination_account: str,
    reason: str,
) -> str:
    """Симулює переказ заощаджень; не змінює рахунки чи вихідні fixtures.

    Сума має бути більшою за нуль. Це ризикова дія, яка у MAS виконується
    лише після окремого схвалення людини.
    """
    result = json.loads(
        _invoke_domain_tool(
            TransferToSavingsInput,
            transfer_to_savings_tool,
            {
                "amount": amount,
                "destination_account": destination_account,
                "reason": reason,
            },
        )
    )
    result["data"]["simulated"] = True
    return json.dumps(result, ensure_ascii=False)


@mcp.resource("finance://budget-rules")
def budget_rules() -> str:
    """Повертає загальний довідник правила 50/30/20 без користувацьких даних."""
    return (
        "Загальне правило 50/30/20: орієнтовно 50% чистого доходу спрямовують "
        "на базові потреби, 30% — на бажання, 20% — на заощадження або "
        "погашення боргів. Це загальний довідник, а не персональна порада."
    )


@mcp.prompt()
def budget_review(period: str, focus: str) -> str:
    """Формує шаблон аналізу бюджету для заданого періоду та фокусу."""
    return (
        f"Перевір бюджет за період {period}, приділивши увагу категорії "
        f"«{focus}». Використовуй лише підтверджені дані фінансових tools."
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
