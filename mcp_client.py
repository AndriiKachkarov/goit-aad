"""MCP stdio client and synchronous tool adapters for the MAS runtime."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool
from mcp import Client, MCPError, StdioServerParameters
from mcp.types import CallToolResult, TextContent, TextResourceContents, Tool
from pydantic import BaseModel

from tools import tool_error
from tools_legacy import (
    CheckBudgetStatusInput,
    QueryTransactionsInput,
    SummarizeSpendingInput,
    TransferToSavingsInput,
)

MCP_TOOL_TIMEOUT_SECONDS = 30.0
MCP_BUDGET_RULES_URI = "finance://budget-rules"
MCP_TOOL_SCHEMAS: dict[str, type[BaseModel]] = {
    "query_transactions": QueryTransactionsInput,
    "summarize_spending": SummarizeSpendingInput,
    "check_budget_status": CheckBudgetStatusInput,
    "transfer_to_savings": TransferToSavingsInput,
}
MCP_TOOL_NAMES = frozenset(MCP_TOOL_SCHEMAS)


@asynccontextmanager
async def _client(server_path: Path) -> AsyncIterator[Client]:
    client = Client(
        StdioServerParameters(
            command=sys.executable,
            args=[str(server_path.resolve(strict=True))],
        ),
        read_timeout_seconds=MCP_TOOL_TIMEOUT_SECONDS,
    )
    try:
        async with client:
            yield client
    except ExceptionGroup as error:
        # A failed stdio handshake can be nested in multiple SDK task groups.
        cause: BaseException = error
        while isinstance(cause, BaseExceptionGroup) and len(cause.exceptions) == 1:
            cause = cause.exceptions[0]
        if isinstance(cause, MCPError):
            raise RuntimeError(f"MCP stdio: {cause}") from error
        raise


def _normalize_tool_result(result: CallToolResult) -> str:
    text = "\n".join(
        block.text for block in result.content if isinstance(block, TextContent)
    )
    if result.is_error:
        return tool_error(text or "MCP tool failed without a text message")

    try:
        payload = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError("MCP tool returned invalid finance JSON") from error
    if not isinstance(payload, dict) or payload.get("status") not in (
        "success",
        "error",
    ):
        raise ValueError("MCP tool returned an invalid finance status")
    return text


def _wrap_mcp_tool(tool: Tool, server_path: Path) -> StructuredTool:
    schema = MCP_TOOL_SCHEMAS[tool.name]

    async def invoke_async(arguments: dict[str, Any]) -> str:
        async with _client(server_path) as client:
            result = await client.call_tool(tool.name, arguments)
        return _normalize_tool_result(result)

    def invoke_sync(**arguments: Any) -> str:
        payload = schema.model_validate(arguments).model_dump(
            mode="json", exclude_none=True
        )
        return asyncio.run(
            asyncio.wait_for(invoke_async(payload), timeout=MCP_TOOL_TIMEOUT_SECONDS)
        )

    return StructuredTool.from_function(
        func=invoke_sync,
        name=tool.name,
        description=tool.description or "",
        args_schema=schema,
        metadata={"transport": "mcp_stdio"},
    )


async def load_finance_mcp_tools(server_path: Path) -> dict[str, BaseTool]:
    """Load the registered finance MCP tools through a real stdio client."""
    server_path = server_path.resolve(strict=True)
    async with _client(server_path) as client:
        loaded = (await client.list_tools()).tools

    names = {tool.name for tool in loaded}
    unexpected = names - MCP_TOOL_NAMES
    missing = MCP_TOOL_NAMES - names
    if unexpected or missing:
        raise ValueError(
            "Unexpected finance MCP tool catalog: "
            f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
        )
    return {tool.name: _wrap_mcp_tool(tool, server_path) for tool in loaded}


async def read_budget_rules(server_path: Path) -> str:
    """Read the fixed finance budget resource over stdio."""
    async with _client(server_path) as client:
        contents = (await client.read_resource(MCP_BUDGET_RULES_URI)).contents
    if len(contents) != 1 or not isinstance(contents[0], TextResourceContents):
        raise RuntimeError(f"MCP resource {MCP_BUDGET_RULES_URI} must return text")
    return contents[0].text


async def render_budget_review(
    server_path: Path,
    *,
    period: str,
    focus: str,
) -> str:
    """Render the budget-review prompt on the MCP server over stdio."""
    async with _client(server_path) as client:
        result = await client.get_prompt(
            "budget_review", {"period": period, "focus": focus}
        )
    messages = result.messages
    if not messages:
        raise RuntimeError("MCP prompt budget_review returned no messages")
    text: list[str] = []
    for message in messages:
        if not isinstance(message.content, TextContent):
            raise RuntimeError("MCP prompt budget_review must return text")
        text.append(message.content.text)
    return "\n".join(text)
