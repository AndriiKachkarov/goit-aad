from __future__ import annotations  # noqa: I001

import os
from collections.abc import Mapping

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage
from langchain_core.runnables import Runnable
from pydantic import BaseModel, SecretStr

from agent import AgentAnswer, REACT_TOOLS
from mas_langgraph import HandoffDecision, MASModels, RouteDecision
from plan_execute import ALL_AGENT_TOOLS, Plan, ReplanDecision
from prompts import FINANCE_SYSTEM_PROMPT
from safety import with_gemini_rate_limit_retry


class ProviderConfig(BaseModel):
    model: str
    api_key: SecretStr


def load_provider_config(
    environ: Mapping[str, str] | None = None,
) -> ProviderConfig | None:
    if environ is None:
        load_dotenv()
        values: Mapping[str, str] = os.environ
    else:
        values = environ

    api_key = values.get("GEMINI_API_KEY", "").strip()
    model = values.get("GEMINI_MODEL", "").strip()
    if not api_key or not model:
        return None
    return ProviderConfig(model=model, api_key=SecretStr(api_key))


def build_gemini_judge_model(config: ProviderConfig) -> Runnable:
    """Створює read-only structured model для post-run оцінювання відповіді."""
    from live_judge import JudgeVerdict

    base_chat = ChatGoogleGenerativeAI(
        model=config.model,
        google_api_key=config.api_key.get_secret_value(),
        temperature=0,
        retries=1,
    )
    return with_gemini_rate_limit_retry(
        base_chat.with_structured_output(JudgeVerdict)
    )


def build_gemini_plan_execute_models(config: ProviderConfig):
    """Створює моделі для вузлів Plan-and-Execute агента."""
    base_chat = ChatGoogleGenerativeAI(
        model=config.model,
        google_api_key=config.api_key.get_secret_value(),
        temperature=0,
        retries=1,
    )

    planner_llm = with_gemini_rate_limit_retry(
        base_chat.with_structured_output(Plan)
    )
    executor_llm = with_gemini_rate_limit_retry(
        base_chat.bind_tools(ALL_AGENT_TOOLS)
    )
    replanner_llm = with_gemini_rate_limit_retry(
        base_chat.with_structured_output(ReplanDecision)
    )

    return planner_llm, executor_llm, replanner_llm


def build_gemini_react_models(config: ProviderConfig) -> tuple[Runnable, Runnable]:
    """Створює LLM для ReAct-вузла та структурованого formatter-а.

    The ReAct graph supplies the shared finance prompt in its messages. The
    formatter adds the same prompt when called independently.
    """
    base_chat = ChatGoogleGenerativeAI(
        model=config.model,
        google_api_key=config.api_key.get_secret_value(),
        temperature=0,
        retries=1,
    )
    agent_model = with_gemini_rate_limit_retry(
        base_chat.bind_tools(REACT_TOOLS)
    )
    structured_model = with_gemini_rate_limit_retry(
        base_chat.with_structured_output(AgentAnswer)
    )

    def finalize(payload: dict[str, object]) -> AgentAnswer:
        messages = list(payload["messages"])
        if (
            not messages
            or not isinstance(messages[0], SystemMessage)
            or messages[0].content != FINANCE_SYSTEM_PROMPT
        ):
            messages.insert(0, SystemMessage(content=FINANCE_SYSTEM_PROMPT))
        if (
            messages
            and getattr(messages[-1], "type", None) == "ai"
            and not getattr(messages[-1], "tool_calls", [])
        ):
            messages = messages[:-1]
        return structured_model.invoke(messages)

    return agent_model, finalize


def build_gemini_mas_models(config: ProviderConfig) -> MASModels:
    """Створює role-specific моделі MAS із structured supervisor router-ом."""
    base_chat = ChatGoogleGenerativeAI(
        model=config.model,
        google_api_key=config.api_key.get_secret_value(),
        temperature=0,
        retries=1,
    )
    router = with_gemini_rate_limit_retry(
        base_chat.with_structured_output(RouteDecision)
    )
    handoff_router = with_gemini_rate_limit_retry(
        base_chat.with_structured_output(HandoffDecision)
    )
    planner = with_gemini_rate_limit_retry(
        base_chat.with_structured_output(Plan)
    )
    replanner = with_gemini_rate_limit_retry(
        base_chat.with_structured_output(ReplanDecision)
    )
    structured_formatter = with_gemini_rate_limit_retry(
        base_chat.with_structured_output(AgentAnswer)
    )

    def finalize(payload: dict[str, object]) -> AgentAnswer:
        messages = list(payload["messages"])
        if (
            not messages
            or not isinstance(messages[0], SystemMessage)
            or FINANCE_SYSTEM_PROMPT not in str(messages[0].content)
        ):
            messages.insert(0, SystemMessage(content=FINANCE_SYSTEM_PROMPT))
        if (
            messages
            and getattr(messages[-1], "type", None) == "ai"
            and not getattr(messages[-1], "tool_calls", [])
        ):
            messages = messages[:-1]
        return structured_formatter.invoke(messages)

    return MASModels(
        router=router,
        handoff_router=handoff_router,
        chat=base_chat,
        formatter=finalize,
        planner=planner,
        executor=base_chat,
        replanner=replanner,
    )



