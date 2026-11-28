from __future__ import annotations

import os
from collections.abc import Mapping

from dotenv import load_dotenv
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel, SecretStr

from agent import AgentAnswer
from tools import TOOLS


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


def build_gemini_models(config: ProviderConfig) -> tuple[Runnable, Runnable]:
    from langchain_google_genai import ChatGoogleGenerativeAI

    chat_model = ChatGoogleGenerativeAI(
        model=config.model,
        google_api_key=config.api_key.get_secret_value(),
        temperature=0,
    )
    agent_model = chat_model.bind_tools(TOOLS)
    structured_model = chat_model.with_structured_output(AgentAnswer)

    def finalize(payload: dict[str, object]) -> object:
        messages = list(payload["messages"])
        if (
            messages
            and getattr(messages[-1], "type", None) == "ai"
            and not getattr(messages[-1], "tool_calls", [])
        ):
            messages = messages[:-1]
        return structured_model.invoke(messages)

    return agent_model, RunnableLambda(finalize)
