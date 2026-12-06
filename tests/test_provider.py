import provider
from agent import AgentAnswer
from prompts import FINANCE_SYSTEM_PROMPT
from pydantic import SecretStr

from provider import (
    build_gemini_react_models,
    load_provider_config,
)


def test_missing_provider_configuration_is_explicitly_skipped() -> None:
    assert load_provider_config({}) is None
    assert load_provider_config({"GEMINI_API_KEY": "secret"}) is None
    assert load_provider_config({"LLM_MODEL": "model"}) is None


def test_provider_config_masks_api_key() -> None:
    config = load_provider_config(
        {"GEMINI_API_KEY": "super-secret", "LLM_MODEL": "gemini-test"}
    )

    assert config is not None
    assert config.model == "gemini-test"
    assert isinstance(config.api_key, SecretStr)
    assert "super-secret" not in repr(config)
    assert "super-secret" not in config.model_dump_json()


def test_provider_config_accepts_gemini_model_alias() -> None:
    config = load_provider_config(
        {"GEMINI_API_KEY": "secret", "GEMINI_MODEL": "gemini-test"}
    )

    assert config is not None
    assert config.model == "gemini-test"


def test_build_gemini_react_models_binds_only_safe_tools(monkeypatch) -> None:
    class FakeChat:
        bound_tools = []
        invocations = []

        def __init__(self, **_kwargs):
            self.structured_schema = None

        def bind_tools(self, tools):
            self.bound_tools = tools
            return self

        def with_structured_output(self, schema):
            self.structured_schema = schema
            return self

        def invoke(self, _payload):
            self.invocations.append(_payload)
            return AgentAnswer(answer="Готово", confidence=1.0, sources=[])

    monkeypatch.setattr(provider, "ChatGoogleGenerativeAI", FakeChat)
    config = provider.ProviderConfig(
        model="gemini-test",
        api_key=SecretStr("secret"),
    )

    agent_model, finalizer = build_gemini_react_models(config)

    assert {tool.name for tool in agent_model.bound_tools} == {
        "query_transactions",
        "summarize_spending",
        "compare_categories",
        "check_budget_status",
        "search_knowledge",
    }
    assert finalizer({"messages": []}).answer == "Готово"
    assert agent_model.invocations[-1][0].content == FINANCE_SYSTEM_PROMPT
