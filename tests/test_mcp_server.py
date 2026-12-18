import asyncio
import json

from mcp import Client
from mcp.types import CallToolResult, TextContent, TextResourceContents

from mcp_server import mcp
from tools import TRANSACTIONS


async def _call_tool(name: str, arguments: dict[str, object]) -> CallToolResult:
    async with Client(mcp) as client:
        return await client.call_tool(name, arguments)


def _tool_text(result: CallToolResult) -> str:
    (content,) = result.content
    assert isinstance(content, TextContent)
    return content.text


def _tool_data(result: CallToolResult) -> dict[str, object]:
    assert not result.is_error
    return json.loads(_tool_text(result))


def test_lists_four_tools() -> None:
    async def check() -> set[str]:
        async with Client(mcp) as client:
            return {tool.name for tool in (await client.list_tools()).tools}

    assert asyncio.run(check()) == {
        "query_transactions",
        "summarize_spending",
        "check_budget_status",
        "transfer_to_savings",
    }


def test_query_products_in_october() -> None:
    response = asyncio.run(
        _call_tool(
            "query_transactions",
            {
                "start_date": "2026-10-01",
                "end_date": "2026-10-31",
                "category": "Продукти",
            },
        )
    )
    result = _tool_data(response)

    assert result["status"] == "success"
    assert result["data"]["total"] == 3800.0
    assert result["data"]["count"] == 3


def test_summarizes_october() -> None:
    response = asyncio.run(
        _call_tool(
            "summarize_spending",
            {"start_date": "2026-10-01", "end_date": "2026-10-31"},
        )
    )
    result = _tool_data(response)

    assert result["status"] == "success"
    assert result["data"]["total"] == 8000.0


def test_rejects_reversed_dates() -> None:
    result = asyncio.run(
        _call_tool(
            "query_transactions",
            {"start_date": "2026-11-01", "end_date": "2026-10-01"},
        )
    )
    assert result.is_error
    assert "пізнішою" in _tool_text(result)


def test_transfer_is_simulated() -> None:
    fixture_before = [transaction.copy() for transaction in TRANSACTIONS]
    response = asyncio.run(
        _call_tool(
            "transfer_to_savings",
            {
                "amount": 250.0,
                "destination_account": "Резерв",
                "reason": "Тестова симуляція",
            },
        )
    )
    result = _tool_data(response)

    assert result["status"] == "success"
    assert result["data"]["simulated"] is True
    assert result["data"]["amount"] == 250.0
    assert TRANSACTIONS == fixture_before


def test_rejects_nonpositive_transfer() -> None:
    result = asyncio.run(
        _call_tool(
            "transfer_to_savings",
            {
                "amount": 0.0,
                "destination_account": "Резерв",
                "reason": "Тестова симуляція",
            },
        )
    )
    assert result.is_error
    assert "greater than 0" in _tool_text(result)


def test_lists_and_reads_budget_rules() -> None:
    async def check() -> tuple[set[str], str]:
        async with Client(mcp) as client:
            listed = await client.list_resources()
            result = await client.read_resource("finance://budget-rules")
        (content,) = result.contents
        assert isinstance(content, TextResourceContents)
        return {resource.uri for resource in listed.resources}, content.text

    resources, content = asyncio.run(check())
    assert "finance://budget-rules" in resources
    assert "50/30/20" in content


def test_lists_and_renders_budget_review() -> None:
    async def check() -> tuple[set[str], str]:
        async with Client(mcp) as client:
            listed = await client.list_prompts()
            rendered = await client.get_prompt(
                "budget_review",
                {"period": "2026-10", "focus": "Продукти"},
            )
        (message,) = rendered.messages
        assert isinstance(message.content, TextContent)
        return {prompt.name for prompt in listed.prompts}, message.content.text

    prompts, rendered = asyncio.run(check())
    assert "budget_review" in prompts
    assert "2026-10" in rendered
    assert "Продукти" in rendered
