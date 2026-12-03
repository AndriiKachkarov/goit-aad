from __future__ import annotations

import os
from collections.abc import Mapping

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, SecretStr

from plan_execute import ALL_AGENT_TOOLS, Plan, ReplanDecision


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
    model = (
        values.get("LLM_MODEL", "").strip()
        or values.get("GEMINI_MODEL", "").strip()
    )
    if not api_key or not model:
        return None
    return ProviderConfig(model=model, api_key=SecretStr(api_key))


def build_gemini_plan_execute_models(config: ProviderConfig):
    """Створює моделі для вузлів Plan-and-Execute агента."""
    base_chat = ChatGoogleGenerativeAI(
        model=config.model,
        google_api_key=config.api_key.get_secret_value(),
        temperature=0,
    )

    planner_llm = base_chat.with_structured_output(Plan)
    executor_llm = base_chat.bind_tools(ALL_AGENT_TOOLS)
    replanner_llm = base_chat.with_structured_output(ReplanDecision)

    return planner_llm, executor_llm, replanner_llm



