import asyncio
import json

import pytest
from mcp.server.fastmcp.exceptions import ToolError

from mcp_server import mcp
from tools import TRANSACTIONS


async def _call_tool(name: str, arguments: dict[str, object]) -> dict[str, object]:
    result = await mcp.call_tool(name, arguments)
    content = result[0] if isinstance(result, tuple) else result
    text = content[0].text
    return json.loads(text)


def test_lists_four_tools() -> None:
    async def check() -> set[str]:
        return {tool.name for tool in await mcp.list_tools()}

    assert asyncio.run(check()) == {
        "query_transactions",
        "summarize_spending",
        "check_budget_status",
        "transfer_to_savings",
    }


def test_query_products_in_october() -> None:
    result = asyncio.run(
        _call_tool(
            "query_transactions",
            {
                "start_date": "2026-10-01",
                "end_date": "2026-10-31",
                "category": "Продукти",
            },
        )
    )

    assert result["status"] == "success"
    assert result["data"]["total"] == 3800.0
    assert result["data"]["count"] == 3


def test_summarizes_october() -> None:
    result = asyncio.run(
        _call_tool(
            "summarize_spending",
            {"start_date": "2026-10-01", "end_date": "2026-10-31"},
        )
    )

    assert result["status"] == "success"
    assert result["data"]["total"] == 8000.0


def test_rejects_reversed_dates() -> None:
    with pytest.raises(ToolError, match="пізнішою"):
        asyncio.run(
            _call_tool(
                "query_transactions",
                {"start_date": "2026-11-01", "end_date": "2026-10-01"},
            )
        )


def test_transfer_is_simulated() -> None:
    fixture_before = [transaction.copy() for transaction in TRANSACTIONS]
    result = asyncio.run(
        _call_tool(
            "transfer_to_savings",
            {
                "amount": 250.0,
                "destination_account": "Резерв",
                "reason": "Тестова симуляція",
            },
        )
    )

    assert result["status"] == "success"
    assert result["data"]["simulated"] is True
    assert result["data"]["amount"] == 250.0
    assert TRANSACTIONS == fixture_before


def test_rejects_nonpositive_transfer() -> None:
    with pytest.raises(ToolError, match="greater than 0"):
        asyncio.run(
            _call_tool(
                "transfer_to_savings",
                {
                    "amount": 0.0,
                    "destination_account": "Резерв",
                    "reason": "Тестова симуляція",
                },
            )
        )


def test_lists_and_reads_budget_rules() -> None:
    async def check() -> tuple[list[object], object]:
        resources = await mcp.list_resources()
        content = await mcp.read_resource("finance://budget-rules")
        return resources, content

    resources, content = asyncio.run(check())

    assert any(str(resource.uri) == "finance://budget-rules" for resource in resources)
    assert "50/30/20" in str(content)


def test_lists_and_renders_budget_review() -> None:
    async def check() -> tuple[list[object], object]:
        prompts = await mcp.list_prompts()
        rendered = await mcp.get_prompt(
            "budget_review",
            {"period": "2026-10", "focus": "Продукти"},
        )
        return prompts, rendered

    prompts, rendered = asyncio.run(check())

    assert "budget_review" in {prompt.name for prompt in prompts}
    assert "2026-10" in str(rendered)
    assert "Продукти" in str(rendered)
