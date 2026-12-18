"""Фінансовий MAS із власною оркестрацією на AG2."""

from __future__ import annotations

import asyncio
import json
import math
import sys
import threading
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from ag2 import Agent
from ag2.config import ModelConfig
from ag2.config.gemini import GeminiConfig
from ag2.context import ConversationContext
from ag2.events import BaseEvent, ModelResponse
from ag2.exceptions import ConfigNotProvidedError
from ag2.response import ResponseProto
from ag2.tools.final import tool as ag2_tool
from ag2.tools.schemas import ToolSchema
from fast_depends.library.serializer import SerializerProto
from google.genai.errors import APIError
from httpx import HTTPError
from mcp import Client, MCPError, StdioServerParameters
from mcp.types import TextContent
from pydantic import BaseModel, ValidationError

from guardrails import (
    RateLimiter,
    input_guardrail,
    output_guardrail,
    redact_public_data,
    tool_guardrail,
)
from knowledge import search_knowledge
from mas_langgraph import ROLE_PROMPTS, AgentRole, HandoffDecision, RouteDecision
from mcp_client import MCP_TOOL_SCHEMAS
from observability import run_traced_async
from plan_execute import HITLDecision, normalize_hitl_decision
from provider import load_provider_config
from safety import (
    begin_retry_telemetry,
    end_retry_telemetry,
    is_gemini_quota_exhausted,
    retry_gemini_api_call,
)
from tools_legacy import (
    CompareCategoriesInput,
    SearchKnowledgeInput,
    TransferToSavingsInput,
    check_budget_status,
    compare_categories,
    query_transactions,
    summarize_spending,
)

MCP_TOOL_DESCRIPTIONS = {
    "query_transactions": query_transactions.description,
    "summarize_spending": summarize_spending.description,
    "check_budget_status": check_budget_status.description,
}

Ag2Status = Literal["completed", "blocked", "interrupted", "error"]
DEFAULT_AG2_MODEL_TIMEOUT_SECONDS = 150

ROUTE_PROMPT = (
    "Ти supervisor фінансової MAS. Обери одну роль за наміром запиту: "
    "billing для багатокрокового плану бюджету, tech для фактів транзакцій "
    "і сум, researcher для загальних правил, general для привітання або "
    "позадоменного запиту. Якщо запит одночасно просить факт транзакції та "
    "рекомендацію, спочатку обери tech. Визначай намір, а не одне ключове слово."
)
HANDOFF_PROMPT = (
    "Ти supervisor фінансової MAS. Оціни оригінальний запит і перевірений "
    "підсумок транзакцій. Після успішного аналізу tech дозволена максимум "
    "одна передача до researcher, лише якщо потрібне пояснення загальних "
    "правил або рекомендація. Інакше поверни handoff=null."
)

ROLE_MCP_TOOLS: dict[AgentRole, tuple[str, ...]] = {
    "billing": ("check_budget_status", "summarize_spending"),
    "tech": ("query_transactions", "summarize_spending"),
    "researcher": (),
    "general": (),
}
ROLE_LOCAL_TOOLS: dict[AgentRole, tuple[str, ...]] = {
    "billing": ("propose_transfer_to_savings",),
    "tech": ("compare_categories",),
    "researcher": ("search_knowledge",),
    "general": (),
}

AG2_ROLE_PROMPTS: dict[AgentRole, str] = {
    **ROLE_PROMPTS,
    "tech": (
        f"{ROLE_PROMPTS['tech']}\n"
        "Для запиту про суму для конкретної категорії та періоду обов'язково "
        "викликай `query_transactions` із відповідними датами й категорією. "
        "Не замінюй цей пошук `summarize_spending`; останній використовуй "
        "для загального підсумку витрат."
    ),
    "billing": (
        f"{ROLE_PROMPTS['billing']}\n"
        "Якщо користувач просить підготувати переказ, після перевірки бюджету "
        "та підсумку витрат викликай лише `propose_transfer_to_savings`. "
        "Переказ виконає операторський resolver після окремого схвалення."
    ),
}

_REQUIRED_ROLE_TOOLS: dict[AgentRole, frozenset[str]] = {
    "billing": frozenset({"check_budget_status", "summarize_spending"}),
    "tech": frozenset({"query_transactions"}),
    "researcher": frozenset({"search_knowledge"}),
    "general": frozenset(),
}


@dataclass(slots=True)
class Ag2Result:
    status: Ag2Status
    answer: str
    agents_used: list[str] = field(default_factory=list)
    tools_called: list[str] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    pending_approval: dict[str, Any] | None = None
    error: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    usage_reason: str | None = None
    verified_transaction_summary: dict[str, Any] | None = None
    retrieved_documents: list[str] = field(default_factory=list)
    retry_events: list[dict[str, Any]] = field(default_factory=list)


@dataclass(slots=True)
class _RunContext:
    session_id: str
    agents_used: list[str] = field(default_factory=list)
    tools_called: list[str] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    verified_transaction_summary: dict[str, Any] | None = None
    retrieved_documents: list[str] = field(default_factory=list)
    retry_events: list[dict[str, Any]] = field(default_factory=list)
    pending_approval: dict[str, Any] | None = None
    usage_records: list[tuple[int, int] | None] = field(default_factory=list)
    tool_attempts: int = 0
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


@dataclass(slots=True)
class _PendingApproval:
    pending_id: str
    session_id: str
    role: Literal["billing"]
    arguments: TransferToSavingsInput


class Ag2ToolExecutionError(RuntimeError):
    """Безпечна помилка виконання локального або MCP tool."""


class _RetryingAG2LLMClient:
    def __init__(self, client: Any) -> None:
        self._client = client
        self.retry_events: list[dict[str, Any]] = []

    async def __call__(
        self,
        messages: Sequence[BaseEvent],
        context: ConversationContext,
        *,
        tools: Iterable[ToolSchema],
        response_schema: ResponseProto[Any] | None,
        serializer: SerializerProto,
    ) -> ModelResponse:
        token = begin_retry_telemetry()
        try:
            return await retry_gemini_api_call(
                lambda: self._client(
                    messages,
                    context,
                    tools=tools,
                    response_schema=response_schema,
                    serializer=serializer,
                )
            )
        finally:
            self.retry_events = end_retry_telemetry(token)
            if hasattr(context, "retry_events"):
                context.retry_events.extend(self.retry_events)


class _RetryingGeminiModelConfig:
    def __init__(self, config: GeminiConfig) -> None:
        self._config = config

    @property
    def provider(self) -> Any:
        return self._config.provider

    @property
    def model(self) -> str:
        return self._config.model

    def copy(self) -> _RetryingGeminiModelConfig:
        return _RetryingGeminiModelConfig(self._config.copy())

    def create(self) -> _RetryingAG2LLMClient:
        return _RetryingAG2LLMClient(self._config.create())

    def create_files_client(self) -> Any:
        return self._config.create_files_client()


class Ag2FinanceMAS:
    """Supervisor і фінансові спеціалісти з незалежною AG2-оркестрацією."""

    def __init__(
        self,
        *,
        mcp_server_path: Path | str | None = None,
        agent_configs: Mapping[str, ModelConfig] | None = None,
        timeout_seconds: int = 30,
        model_timeout_seconds: int = DEFAULT_AG2_MODEL_TIMEOUT_SECONDS,
        max_tool_calls: int = 8,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        if timeout_seconds < 1:
            raise ValueError("timeout_seconds must be at least 1")
        if model_timeout_seconds < 1:
            raise ValueError("model_timeout_seconds must be at least 1")
        if max_tool_calls < 1:
            raise ValueError("max_tool_calls must be at least 1")

        self.mcp_server_path = Path(
            mcp_server_path or Path(__file__).with_name("mcp_server.py")
        ).resolve()
        self.timeout_seconds = timeout_seconds
        self.model_timeout_seconds = model_timeout_seconds
        self.max_tool_calls = max_tool_calls
        self.rate_limiter = rate_limiter or RateLimiter()
        self._agent_configs = dict(agent_configs or {})
        self._pending_approvals: dict[str, _PendingApproval] = {}
        self._pending_lock = threading.Lock()

        if not self._agent_configs:
            provider = load_provider_config()
            if provider is not None:
                self._agent_configs = {
                    name: GeminiConfig(
                        model=provider.model,
                        api_key=provider.api_key.get_secret_value(),
                        temperature=0,
                    )
                    for name in (
                        "supervisor",
                        "handoff",
                        "billing",
                        "tech",
                        "researcher",
                        "general",
                    )
                }

    async def run(self, query: str, *, session_id: str) -> Ag2Result:
        trusted_session_id = (
            session_id.strip() if isinstance(session_id, str) else ""
        )
        context = _RunContext(session_id=trusted_session_id)
        if not trusted_session_id:
            return self._result(
                context,
                status="blocked",
                answer="A trusted, non-empty session ID is required.",
            )

        safe, guarded_query = input_guardrail(query)
        if not safe:
            context.events.append(
                {
                    "event": "input_guardrail",
                    "status": "blocked",
                    "reason": guarded_query,
                }
            )
            return self._result(
                context,
                status="blocked",
                answer=guarded_query,
            )
        context.events.append(
            {"event": "input_guardrail", "status": "passed"}
        )
        query = guarded_query

        allowed, rate_reason = self.rate_limiter.check(trusted_session_id)
        if not allowed:
            context.events.append(
                {
                    "event": "rate_limit",
                    "status": "blocked",
                    "reason": rate_reason,
                }
            )
            return self._result(
                context,
                status="blocked",
                answer=rate_reason,
            )
        context.events.append({"event": "rate_limit", "status": "passed"})

        try:
            route = await self._ask_structured(
                context,
                config_name="supervisor",
                role_name="supervisor",
                prompt=ROUTE_PROMPT,
                query=query,
                response_schema=RouteDecision,
            )
            if not isinstance(route, RouteDecision):
                raise ValueError("Supervisor returned an invalid route.")

            role = route.action
            context.events.append(
                {"event": "route", "agent": "supervisor", "role": role}
            )
            answer = await self._ask_role(context, role, query)
            self._require_role_tools(context, role)
            if context.pending_approval is not None:
                return self._result(
                    context,
                    status="interrupted",
                    answer="Transfer is waiting for operator approval.",
                    pending_approval=context.pending_approval,
                )

            if role == "tech":
                decision = await self._ask_structured(
                    context,
                    config_name="handoff",
                    role_name="supervisor",
                    prompt=HANDOFF_PROMPT,
                    query=self._handoff_query(query, context),
                    response_schema=HandoffDecision,
                )
                if not isinstance(decision, HandoffDecision):
                    raise ValueError("Supervisor returned an invalid handoff.")
                context.events.append(
                    {
                        "event": "handoff_decision",
                        "agent": "supervisor",
                        "to": decision.handoff,
                    }
                )
                if decision.handoff == "researcher":
                    context.events.append(
                        {
                            "event": "handoff",
                            "from": "tech",
                            "to": "researcher",
                        }
                    )
                    researcher_query = self._handoff_query(query, context)
                    researcher_answer = await self._ask_role(
                        context, "researcher", researcher_query
                    )
                    self._require_role_tools(context, "researcher")
                    answer = f"{answer}\n\n{researcher_answer}"

            return self._result(context, status="completed", answer=answer)
        except (
            Ag2ToolExecutionError,
            APIError,
            ConfigNotProvidedError,
            ExceptionGroup,
            HTTPError,
            MCPError,
            OSError,
            RuntimeError,
            TimeoutError,
            ValidationError,
            ValueError,
        ) as error:
            if context.pending_approval is not None:
                return self._result(
                    context,
                    status="interrupted",
                    answer="Transfer is waiting for operator approval.",
                    pending_approval=context.pending_approval,
                )
            message = self._error_message(error)
            context.events.append(
                {
                    "event": "run_error",
                    "error_type": type(error).__name__,
                }
            )
            return self._result(
                context,
                status="error",
                answer=message,
                error=message,
            )

    async def resolve_approval(
        self,
        pending_id: str,
        decision: HITLDecision,
        *,
        session_id: str,
    ) -> Ag2Result:
        trusted_session_id = (
            session_id.strip() if isinstance(session_id, str) else ""
        )
        context = _RunContext(session_id=trusted_session_id)
        if not trusted_session_id:
            return self._result(
                context,
                status="blocked",
                answer="A trusted, non-empty session ID is required.",
            )
        if not isinstance(pending_id, str) or not pending_id.strip():
            return self._result(
                context,
                status="blocked",
                answer="A valid pending approval ID is required.",
            )
        try:
            normalized = normalize_hitl_decision(decision)
        except (ValidationError, ValueError) as error:
            message = "Invalid operator decision."
            context.events.append(
                {
                    "event": "approval",
                    "status": "error",
                    "error_type": type(error).__name__,
                }
            )
            return self._result(
                context,
                status="error",
                answer=message,
                error=message,
            )

        with self._pending_lock:
            pending = self._pending_approvals.get(pending_id)
        if pending is None:
            return self._result(
                context,
                status="blocked",
                answer="Pending approval was not found or was already consumed.",
            )
        if pending.session_id != trusted_session_id:
            return self._result(
                context,
                status="blocked",
                answer="Pending approval belongs to a different session.",
            )
        if pending.role != "billing":
            return self._result(
                context,
                status="blocked",
                answer="Only billing proposals can be approved.",
            )

        arguments = pending.arguments
        if normalized.decision == "edit":
            try:
                arguments = TransferToSavingsInput.model_validate(
                    normalized.args
                )
            except ValidationError as error:
                message = "Invalid edited transfer arguments."
                context.events.append(
                    {
                        "event": "approval",
                        "role": pending.role,
                        "status": "error",
                        "error_type": type(error).__name__,
                    }
                )
                return self._result(
                    context,
                    status="error",
                    answer=message,
                    error=message,
                )

        with self._pending_lock:
            if self._pending_approvals.get(pending_id) is not pending:
                return self._result(
                    context,
                    status="blocked",
                    answer="Pending approval was already consumed.",
                )
            del self._pending_approvals[pending_id]

        context.agents_used.append(pending.role)
        context.events.append(
            {
                "event": "approval",
                "role": pending.role,
                "decision": normalized.decision,
                "status": "accepted",
            }
        )
        if normalized.decision == "reject":
            return self._result(
                context,
                status="completed",
                answer="Переказ відхилено оператором.",
            )

        try:
            result = await self._execute_approved_transfer(context, arguments)
        except (
            Ag2ToolExecutionError,
            ExceptionGroup,
            MCPError,
            OSError,
            RuntimeError,
            TimeoutError,
        ) as error:
            message = self._error_message(error)
            context.events.append(
                {"event": "run_error", "error_type": type(error).__name__}
            )
            return self._result(
                context,
                status="error",
                answer=message,
                error=message,
            )

        transfer_data = result["data"]
        if transfer_data.get("simulated") is not True:
            message = "MCP did not confirm a simulated transfer."
            return self._result(
                context,
                status="error",
                answer=message,
                error=message,
            )
        return self._result(
            context,
            status="completed",
            answer=(
                f"Симуляцію переказу {arguments.amount} грн "
                f"на рахунок «{arguments.destination_account}» виконано."
            ),
        )

    async def _ask_structured(
        self,
        context: _RunContext,
        *,
        config_name: str,
        role_name: str,
        prompt: str,
        query: str,
        response_schema: type[BaseModel],
    ) -> BaseModel:
        async def invoke() -> BaseModel:
            agent = self._agent(
                config_name=config_name,
                role_name=role_name,
                prompt=prompt,
                tools=(),
                context=context,
            )
            usage_index = len(context.usage_records)
            context.usage_records.append(None)
            reply = await asyncio.wait_for(
                agent.ask(
                    query,
                    response_schema=response_schema,
                    ttl_seconds=self.model_timeout_seconds,
                ),
                timeout=self.model_timeout_seconds,
            )
            response = await asyncio.wait_for(
                reply.content(),
                timeout=self.model_timeout_seconds,
            )
            await self._record_usage(context, reply, usage_index)
            if not isinstance(response, response_schema):
                raise ValueError("AG2 returned an invalid structured response.")
            return response

        response, _ = await run_traced_async(
            f"AG2 {role_name} {config_name}",
            invoke,
            metadata={"framework": "ag2", "agent": role_name},
            trace_output=lambda _value: {
                "status": "completed",
                "agent": role_name,
            },
        )
        return response

    async def _ask_role(
        self,
        context: _RunContext,
        role: AgentRole,
        query: str,
    ) -> str:
        async def invoke() -> str:
            tools = self._build_role_tools(context, role)
            agent = self._agent(
                config_name=role,
                role_name=role,
                prompt=AG2_ROLE_PROMPTS[role],
                tools=tools,
                context=context,
            )
            usage_index = len(context.usage_records)
            context.usage_records.append(None)
            reply = await asyncio.wait_for(
                agent.ask(
                    query,
                    ttl_seconds=self.model_timeout_seconds,
                ),
                timeout=self.model_timeout_seconds,
            )
            response = await asyncio.wait_for(
                reply.content(),
                timeout=self.model_timeout_seconds,
            )
            await self._record_usage(context, reply, usage_index)
            if not isinstance(response, str) or not response.strip():
                raise ValueError(f"{role} returned an empty answer.")
            if context.failures:
                raise Ag2ToolExecutionError(context.failures[-1])
            return response.strip()

        response, _ = await run_traced_async(
            f"AG2 agent {role}",
            invoke,
            metadata={"framework": "ag2", "agent": role},
            trace_output=lambda _value: {
                "status": "completed",
                "agent": role,
            },
        )
        return response

    @staticmethod
    async def _record_usage(
        context: _RunContext,
        reply: Any,
        usage_index: int,
    ) -> None:
        report = await reply.usage()
        input_value = report.total.prompt_tokens
        output_value = report.total.completion_tokens

        def token_count(value: Any) -> int | None:
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                and value >= 0
                and int(value) == value
            ):
                return int(value)
            return None

        input_tokens = token_count(input_value)
        output_tokens = token_count(output_value)
        if input_tokens is None or output_tokens is None:
            context.usage_records[usage_index] = None
            context.events.append(
                {
                    "event": "usage",
                    "status": "unavailable",
                    "reason": "AG2 response did not report complete token usage.",
                }
            )
            return
        context.usage_records[usage_index] = (input_tokens, output_tokens)
        context.events.append(
            {
                "event": "usage",
                "status": "reported",
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
            }
        )

    def _agent(
        self,
        *,
        config_name: str,
        role_name: str,
        prompt: str,
        tools: tuple[Any, ...] | list[Any],
        context: _RunContext,
    ) -> Agent:
        try:
            config = self._agent_configs[config_name]
        except KeyError as error:
            raise ConfigNotProvidedError(
                f"No AG2 model configuration for {config_name}."
            ) from error
        if isinstance(config, GeminiConfig):
            config = _RetryingGeminiModelConfig(config)

        if role_name not in context.agents_used:
            context.agents_used.append(role_name)
        context.events.append(
            {"event": "agent", "agent": role_name, "status": "started"}
        )
        return Agent(
            name=f"finance-{config_name}",
            prompt=prompt,
            config=config,
            tools=tools,
        )

    def _build_role_tools(
        self,
        context: _RunContext,
        role: AgentRole,
    ) -> list[Any]:
        tools = [
            self._build_mcp_tool(context, role, name)
            for name in ROLE_MCP_TOOLS[role]
        ]
        if "compare_categories" in ROLE_LOCAL_TOOLS[role]:
            tools.append(self._build_compare_categories_tool(context, role))
        if "search_knowledge" in ROLE_LOCAL_TOOLS[role]:
            tools.append(self._build_search_knowledge_tool(context, role))
        if "propose_transfer_to_savings" in ROLE_LOCAL_TOOLS[role]:
            tools.append(self._build_propose_transfer_tool(context, role))
        return tools

    def _build_propose_transfer_tool(
        self,
        context: _RunContext,
        role: AgentRole,
    ) -> Any:
        async def propose_transfer_to_savings(
            amount: float,
            destination_account: str,
            reason: str,
        ) -> str:
            name = "propose_transfer_to_savings"
            await self._reserve_tool_call(context, role, name)
            if not tool_guardrail(role, name):
                self._record_tool_error(context, role, name, "PermissionError")
                raise Ag2ToolExecutionError(
                    f"Role {role!r} is not authorized to call {name!r}."
                )
            try:
                validated = TransferToSavingsInput.model_validate(
                    {
                        "amount": amount,
                        "destination_account": destination_account,
                        "reason": reason,
                    }
                )
            except ValidationError as error:
                self._record_tool_error(context, role, name, "ValidationError")
                raise Ag2ToolExecutionError(
                    "Invalid arguments for transfer proposal."
                ) from error

            pending = _PendingApproval(
                pending_id=uuid4().hex,
                session_id=context.session_id,
                role="billing",
                arguments=validated,
            )
            with self._pending_lock:
                self._pending_approvals[pending.pending_id] = pending
            context.pending_approval = {
                "pending_id": pending.pending_id,
                "role": pending.role,
                "args": validated.model_dump(mode="json"),
            }
            self._record_tool_success(
                context,
                role,
                name,
                transport="local",
            )
            return json.dumps(
                {
                    "status": "success",
                    "data": {
                        "pending_id": pending.pending_id,
                        "status": "pending",
                    },
                }
            )

        return ag2_tool(
            propose_transfer_to_savings,
            name="propose_transfer_to_savings",
            description=(
                "Підготуй симульований переказ для окремого схвалення оператора. "
                "Цей tool не виконує переказ."
            ),
            timeout=self.timeout_seconds,
        )

    def _build_mcp_tool(
        self,
        context: _RunContext,
        role: AgentRole,
        name: str,
    ) -> Any:
        if name == "query_transactions":

            async def invoke(
                start_date: date,
                end_date: date,
                category: str | None = None,
            ) -> str:
                return await self._invoke_mcp(
                    context,
                    role,
                    name,
                    {
                        "start_date": start_date,
                        "end_date": end_date,
                        "category": category,
                    },
                )

        elif name == "summarize_spending":

            async def invoke(
                start_date: date,
                end_date: date,
                categories: list[str] | None = None,
            ) -> str:
                return await self._invoke_mcp(
                    context,
                    role,
                    name,
                    {
                        "start_date": start_date,
                        "end_date": end_date,
                        "categories": categories,
                    },
                )

        elif name == "check_budget_status":

            async def invoke(
                month: str,
                categories: list[str] | None = None,
            ) -> str:
                return await self._invoke_mcp(
                    context,
                    role,
                    name,
                    {"month": month, "categories": categories},
                )

        else:
            raise ValueError(f"Unsupported model MCP tool: {name}.")

        return ag2_tool(
            invoke,
            name=name,
            description=MCP_TOOL_DESCRIPTIONS[name],
            timeout=self.timeout_seconds,
        )

    def _build_compare_categories_tool(
        self,
        context: _RunContext,
        role: AgentRole,
    ) -> Any:
        async def invoke(
            start_date: date,
            end_date: date,
            category_a: str,
            category_b: str,
        ) -> str:
            return await self._invoke_local(
                context,
                role,
                "compare_categories",
                CompareCategoriesInput,
                compare_categories,
                {
                    "start_date": start_date,
                    "end_date": end_date,
                    "category_a": category_a,
                    "category_b": category_b,
                },
                transport="local",
            )

        return ag2_tool(
            invoke,
            name="compare_categories",
            description=compare_categories.description,
            timeout=self.timeout_seconds,
        )

    def _build_search_knowledge_tool(
        self,
        context: _RunContext,
        role: AgentRole,
    ) -> Any:
        async def invoke(query: str) -> str:
            return await self._invoke_local(
                context,
                role,
                "search_knowledge",
                SearchKnowledgeInput,
                search_knowledge,
                {"query": query},
                transport="chromadb",
            )

        return ag2_tool(
            invoke,
            name="search_knowledge",
            description=search_knowledge.description,
            timeout=self.timeout_seconds,
        )

    async def _invoke_mcp(
        self,
        context: _RunContext,
        role: AgentRole,
        name: str,
        arguments: dict[str, Any],
    ) -> str:
        await self._reserve_tool_call(context, role, name)
        if not tool_guardrail(role, name):
            self._record_tool_error(context, role, name, "PermissionError")
            raise Ag2ToolExecutionError(
                f"Role {role!r} is not authorized to call {name!r}."
            )
        try:
            schema = MCP_TOOL_SCHEMAS[name]
            validated = schema.model_validate(arguments)
        except (KeyError, ValidationError) as error:
            self._record_tool_error(context, role, name, type(error).__name__)
            raise Ag2ToolExecutionError(
                f"Invalid arguments for MCP tool {name!r}."
            ) from error

        payload = validated.model_dump(mode="json", exclude_none=True)
        async def invoke_mcp() -> Any:
            async with Client(
                StdioServerParameters(
                    command=sys.executable,
                    args=[str(self.mcp_server_path)],
                ),
                read_timeout_seconds=self.timeout_seconds,
            ) as client:
                return await asyncio.wait_for(
                    client.call_tool(name, payload),
                    timeout=self.timeout_seconds,
                )

        try:
            result, _ = await run_traced_async(
                f"MCP tool {name}",
                invoke_mcp,
                metadata={
                    "framework": "ag2",
                    "agent": role,
                    "tool": name,
                    "transport": "mcp_stdio",
                },
                trace_output=lambda response: {
                    "tool": name,
                    "transport": "mcp_stdio",
                    "status": "error" if response.is_error else "completed",
                },
            )
        except (ConnectionError, MCPError, OSError, RuntimeError, TimeoutError) as error:
            self._record_tool_error(context, role, name, type(error).__name__)
            raise Ag2ToolExecutionError(
                f"MCP stdio call failed for {name!r}."
            ) from error
        except ExceptionGroup as error:
            self._record_tool_error(context, role, name, type(error).__name__)
            raise Ag2ToolExecutionError(
                f"MCP stdio call failed for {name!r}."
            ) from error

        text = "\n".join(
            block.text for block in result.content if isinstance(block, TextContent)
        )
        if result.is_error:
            self._record_tool_error(context, role, name, "MCPToolError")
            raise Ag2ToolExecutionError(f"MCP tool {name!r} returned an error.")
        payload_result = self._parse_tool_payload(context, role, name, text)
        if name == "query_transactions":
            data = payload_result["data"]
            context.verified_transaction_summary = {
                "start_date": payload["start_date"],
                "end_date": payload["end_date"],
                "category": payload.get("category"),
                "total": data.get("total"),
                "count": data.get("count"),
            }
        self._record_tool_success(
            context,
            role,
            name,
            transport="mcp_stdio",
        )
        return text

    async def _execute_approved_transfer(
        self,
        context: _RunContext,
        arguments: TransferToSavingsInput,
    ) -> dict[str, Any]:
        validated = TransferToSavingsInput.model_validate(
            arguments.model_dump(mode="python")
        )
        payload = validated.model_dump(mode="json", exclude_none=True)
        name = "transfer_to_savings"
        async def invoke_mcp() -> Any:
            async with Client(
                StdioServerParameters(
                    command=sys.executable,
                    args=[str(self.mcp_server_path)],
                ),
                read_timeout_seconds=self.timeout_seconds,
            ) as client:
                return await asyncio.wait_for(
                    client.call_tool(name, payload),
                    timeout=self.timeout_seconds,
                )

        try:
            result, _ = await run_traced_async(
                "MCP approved simulated transfer",
                invoke_mcp,
                metadata={
                    "framework": "ag2",
                    "agent": "billing",
                    "tool": name,
                    "transport": "mcp_stdio",
                },
                trace_output=lambda response: {
                    "tool": name,
                    "transport": "mcp_stdio",
                    "status": "error" if response.is_error else "completed",
                },
            )
        except (ConnectionError, MCPError, OSError, RuntimeError, TimeoutError) as error:
            self._record_tool_error(
                context, "billing", name, type(error).__name__
            )
            raise Ag2ToolExecutionError(
                "Approved transfer failed over MCP stdio."
            ) from error
        except ExceptionGroup as error:
            self._record_tool_error(
                context, "billing", name, type(error).__name__
            )
            raise Ag2ToolExecutionError(
                "Approved transfer failed over MCP stdio."
            ) from error

        text = "\n".join(
            block.text for block in result.content if isinstance(block, TextContent)
        )
        if result.is_error:
            self._record_tool_error(context, "billing", name, "MCPToolError")
            raise Ag2ToolExecutionError("Approved transfer returned an MCP error.")
        payload_result = self._parse_tool_payload(
            context, "billing", name, text
        )
        if payload_result["data"].get("simulated") is not True:
            self._record_tool_error(context, "billing", name, "NotSimulated")
            raise Ag2ToolExecutionError(
                "MCP did not confirm that the transfer was simulated."
            )
        self._record_tool_success(
            context,
            "billing",
            name,
            transport="mcp_stdio",
        )
        return payload_result

    async def _invoke_local(
        self,
        context: _RunContext,
        role: AgentRole,
        name: str,
        schema: type[BaseModel],
        local_tool: Any,
        arguments: dict[str, Any],
        *,
        transport: str,
    ) -> str:
        await self._reserve_tool_call(context, role, name)
        if not tool_guardrail(role, name):
            self._record_tool_error(context, role, name, "PermissionError")
            raise Ag2ToolExecutionError(
                f"Role {role!r} is not authorized to call {name!r}."
            )
        try:
            validated = schema.model_validate(arguments)
        except ValidationError as error:
            self._record_tool_error(context, role, name, "ValidationError")
            raise Ag2ToolExecutionError(
                f"Invalid arguments for local tool {name!r}."
            ) from error

        payload = validated.model_dump(mode="json", exclude_none=True)
        async def invoke_local() -> str:
            result = await asyncio.to_thread(local_tool.invoke, payload)
            return str(result)

        try:
            raw_result, _ = await run_traced_async(
                f"AG2 local tool {name}",
                invoke_local,
                metadata={
                    "framework": "ag2",
                    "agent": role,
                    "tool": name,
                    "transport": transport,
                },
                trace_output=lambda _value: {
                    "tool": name,
                    "transport": transport,
                    "status": "completed",
                },
            )
        except (RuntimeError, ValueError, OSError) as error:
            self._record_tool_error(context, role, name, type(error).__name__)
            raise Ag2ToolExecutionError(
                f"Local tool {name!r} failed."
            ) from error
        text = raw_result
        payload_result = self._parse_tool_payload(context, role, name, text)
        if name == "search_knowledge":
            documents = payload_result["data"].get("documents", [])
            if isinstance(documents, list):
                context.retrieved_documents = [
                    str(document) for document in documents
                ]
        self._record_tool_success(context, role, name, transport=transport)
        return text

    async def _reserve_tool_call(
        self,
        context: _RunContext,
        role: AgentRole,
        name: str,
    ) -> None:
        async with context.lock:
            if context.pending_approval is not None:
                self._record_tool_error(context, role, name, "ApprovalPending")
                raise Ag2ToolExecutionError(
                    "No further tool calls are allowed while approval is pending."
                )
            if context.tool_attempts >= self.max_tool_calls:
                self._record_tool_error(context, role, name, "ToolLimitExceeded")
                raise Ag2ToolExecutionError("AG2 tool-call limit exceeded.")
            context.tool_attempts += 1

    @staticmethod
    def _parse_tool_payload(
        context: _RunContext,
        role: AgentRole,
        name: str,
        text: str,
    ) -> dict[str, Any]:
        try:
            value = json.loads(text)
        except json.JSONDecodeError as error:
            Ag2FinanceMAS._record_tool_error(
                context, role, name, "InvalidJSON"
            )
            raise Ag2ToolExecutionError(
                f"Tool {name!r} returned invalid JSON."
            ) from error
        if (
            not isinstance(value, dict)
            or value.get("status") != "success"
            or not isinstance(value.get("data"), dict)
        ):
            Ag2FinanceMAS._record_tool_error(
                context, role, name, "InvalidToolResult"
            )
            raise Ag2ToolExecutionError(
                f"Tool {name!r} returned an invalid result."
            )
        return value

    @staticmethod
    def _record_tool_success(
        context: _RunContext,
        role: AgentRole,
        name: str,
        *,
        transport: str,
    ) -> None:
        context.tools_called.append(name)
        context.events.append(
            {
                "event": "tool_call",
                "agent": role,
                "tool": name,
                "transport": transport,
                "status": "completed",
            }
        )

    @staticmethod
    def _record_tool_error(
        context: _RunContext,
        role: AgentRole,
        name: str,
        error_type: str,
    ) -> None:
        failure = f"Tool {name!r} failed ({error_type})."
        context.failures.append(failure)
        context.events.append(
            {
                "event": "tool_call",
                "agent": role,
                "tool": name,
                "transport": (
                    "mcp_stdio"
                    if name in MCP_TOOL_SCHEMAS
                    else "chromadb"
                    if name == "search_knowledge"
                    else "local"
                ),
                "status": "error",
                "error_type": error_type,
            }
        )

    def _require_role_tools(
        self,
        context: _RunContext,
        role: AgentRole,
    ) -> None:
        observed = set(context.tools_called)
        missing = _REQUIRED_ROLE_TOOLS[role] - observed
        if missing:
            names = ", ".join(sorted(missing))
            raise Ag2ToolExecutionError(
                f"Role {role!r} did not successfully call required tools: {names}."
            )

    @staticmethod
    def _handoff_query(query: str, context: _RunContext) -> str:
        summary = context.verified_transaction_summary
        if summary is None:
            raise Ag2ToolExecutionError(
                "A tech-to-researcher handoff requires verified MCP transaction data."
            )
        return (
            f"Оригінальний запит: {query}\n"
            "Перевірений підсумок транзакцій з MCP: "
            f"{json.dumps(summary, ensure_ascii=False)}"
        )

    @staticmethod
    def _error_message(error: Exception) -> str:
        if is_gemini_quota_exhausted(error):
            return "AG2 provider quota exhausted (HTTP 429)."
        if isinstance(error, BaseExceptionGroup):
            for nested in error.exceptions:
                message = Ag2FinanceMAS._error_message(nested)
                if "HTTP" in message:
                    return message
            return "AG2 request failed (ExceptionGroup)."
        if isinstance(error, Ag2ToolExecutionError):
            return str(error)
        if isinstance(error, ValidationError):
            return "AG2 returned an invalid structured response."
        if isinstance(error, TimeoutError):
            return "AG2 request timed out."
        if isinstance(error, APIError):
            code = error.code if isinstance(error.code, int) else "unknown"
            return f"AG2 provider request failed (HTTP {code})."
        return f"AG2 request failed ({type(error).__name__})."

    @staticmethod
    def _result(
        context: _RunContext,
        *,
        status: Ag2Status,
        answer: str,
        error: str | None = None,
        pending_approval: dict[str, Any] | None = None,
    ) -> Ag2Result:
        safe_answer = output_guardrail(answer)[0]
        context.events.append(
            {"event": "result", "status": status, "answer": safe_answer}
        )
        safe_error = output_guardrail(error)[0] if error is not None else None
        pending = (
            pending_approval
            if pending_approval is not None
            else context.pending_approval
        )
        usage_records = context.usage_records
        if usage_records and all(record is not None for record in usage_records):
            input_tokens = sum(
                record[0] for record in usage_records if record is not None
            )
            output_tokens = sum(
                record[1] for record in usage_records if record is not None
            )
            usage_reason = None
        else:
            input_tokens = None
            output_tokens = None
            usage_reason = (
                "No complete token usage was reported by every AG2 model call."
            )
        return Ag2Result(
            status=status,
            answer=safe_answer,
            agents_used=list(context.agents_used),
            tools_called=list(context.tools_called),
            events=redact_public_data(context.events),
            pending_approval=redact_public_data(pending),
            error=safe_error,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            usage_reason=usage_reason,
            verified_transaction_summary=redact_public_data(
                context.verified_transaction_summary
            ),
            retrieved_documents=redact_public_data(
                context.retrieved_documents
            ),
            retry_events=redact_public_data(context.retry_events),
        )
