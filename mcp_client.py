"""MCP stdio client and synchronous tool adapters for the MAS runtime."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from langchain_core.messages import BaseMessage, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from pydantic import BaseModel

from tools_legacy import (
    CheckBudgetStatusInput,
    QueryTransactionsInput,
    SummarizeSpendingInput,
    TransferToSavingsInput,
)

MCP_SERVER_NAME = "finance"
MCP_TOOL_TIMEOUT_SECONDS = 30.0
MCP_TOOL_SCHEMAS: dict[str, type[BaseModel]] = {
    "query_transactions": QueryTransactionsInput,
    "summarize_spending": SummarizeSpendingInput,
    "check_budget_status": CheckBudgetStatusInput,
    "transfer_to_savings": TransferToSavingsInput,
}
MCP_TOOL_NAMES = frozenset(MCP_TOOL_SCHEMAS)


def _client(server_path: Path) -> MultiServerMCPClient:
    absolute_server_path = server_path.resolve(strict=True)
    return MultiServerMCPClient(
        {
            MCP_SERVER_NAME: {
                "transport": "stdio",
                "command": sys.executable,
                "args": [str(absolute_server_path)],
            }
        }
    )


def _content_text(value: Any) -> str:
    if isinstance(value, BaseMessage):
        value = value.content
    if isinstance(value, str):
        return value
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        text_parts = [
            str(item["text"])
            for item in value
            if isinstance(item, Mapping) and "text" in item
        ]
        if text_parts:
            return "\n".join(text_parts)
    return str(value)


def _normalize_tool_result(result: Any) -> str:
    if isinstance(result, ToolMessage) and result.status == "error":
        payload: dict[str, Any] = {
            "status": "error",
            "error": _content_text(result.content),
        }
    else:
        text = _content_text(result)
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            payload = {"status": "success", "data": {"content": text}}
        else:
            if isinstance(parsed, Mapping) and parsed.get("status") in {
                "success",
                "error",
            }:
                payload = dict(parsed)
            else:
                payload = {"status": "success", "data": parsed}
    return json.dumps(payload, ensure_ascii=False, default=str)


def wrap_mcp_tool(
    tool: BaseTool,
    *,
    timeout_seconds: float = MCP_TOOL_TIMEOUT_SECONDS,
) -> StructuredTool:
    """Wrap an async MCP tool for the existing sync runtime and retain its schema."""
    try:
        schema = MCP_TOOL_SCHEMAS[tool.name]
    except KeyError as error:
        raise ValueError(f"Unregistered finance MCP tool: {tool.name!r}") from error

    async def invoke_async(arguments: dict[str, Any]) -> Any:
        return await asyncio.wait_for(
            tool.ainvoke(arguments),
            timeout=timeout_seconds,
        )

    def invoke_sync(**arguments: Any) -> str:
        return _normalize_tool_result(asyncio.run(invoke_async(arguments)))

    return StructuredTool.from_function(
        func=invoke_sync,
        name=tool.name,
        description=tool.description,
        args_schema=schema,
        metadata={**(tool.metadata or {}), "transport": "mcp_stdio"},
    )


async def load_finance_mcp_tools(server_path: Path) -> dict[str, BaseTool]:
    """Load the registered finance MCP tools through a real stdio client."""
    client = _client(server_path)
    loaded = await client.get_tools(server_name=MCP_SERVER_NAME)
    tools = {tool.name: wrap_mcp_tool(tool) for tool in loaded}
    unexpected = tools.keys() - MCP_TOOL_NAMES
    missing = MCP_TOOL_NAMES - tools.keys()
    if unexpected or missing:
        raise ValueError(
            "Unexpected finance MCP tool catalog: "
            f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
        )
    return tools


async def read_budget_rules(server_path: Path) -> str:
    """Read the fixed finance budget resource over stdio."""
    client = _client(server_path)
    resources = await client.get_resources(
        server_name=MCP_SERVER_NAME,
        uris=["finance://budget-rules"],
    )
    if len(resources) != 1:
        raise RuntimeError("MCP resource finance://budget-rules was not returned")
    return resources[0].as_string()


async def render_budget_review(
    server_path: Path,
    *,
    period: str,
    focus: str,
) -> str:
    """Render the budget-review prompt on the MCP server over stdio."""
    client = _client(server_path)
    messages = await client.get_prompt(
        MCP_SERVER_NAME,
        "budget_review",
        arguments={"period": period, "focus": focus},
    )
    if not messages:
        raise RuntimeError("MCP prompt budget_review returned no messages")
    return "\n".join(_content_text(message) for message in messages)
