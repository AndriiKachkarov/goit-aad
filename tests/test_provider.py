from pydantic import SecretStr

import provider
from agent import AgentAnswer
from mas_langgraph import HandoffDecision, MASModels, RouteDecision
from plan_execute import Plan, ReplanDecision
from prompts import FINANCE_SYSTEM_PROMPT
from provider import (
    build_gemini_mas_models,
    build_gemini_plan_execute_models,
    build_gemini_react_models,
    load_provider_config,
)


def test_missing_provider_configuration_is_explicitly_skipped() -> None:
    assert load_provider_config({}) is None
    assert load_provider_config({"GEMINI_API_KEY": "secret"}) is None


def test_provider_config_masks_api_key() -> None:
    config = load_provider_config(
        {"GEMINI_API_KEY": "super-secret", "GEMINI_MODEL": "gemini-test"}
    )

    assert config is not None
    assert config.model == "gemini-test"
    assert isinstance(config.api_key, SecretStr)
    assert "super-secret" not in repr(config)
    assert "super-secret" not in config.model_dump_json()


def test_provider_config_accepts_gemini_model() -> None:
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


def test_build_gemini_mas_models_uses_structured_router(monkeypatch) -> None:
    class StructuredModel:
        def __init__(self, schema):
            self.schema = schema

        def invoke(self, _payload):
            return AgentAnswer(answer="Готово", confidence=1.0, sources=[])

    class FakeChat:
        instances = []

        def __init__(self, **_kwargs):
            self.schemas = []
            self.invocations = []
            self.__class__.instances.append(self)

        def with_structured_output(self, schema):
            self.schemas.append(schema)
            return StructuredModel(schema)

        def bind_tools(self, tools):
            self.bound_tools = tools
            return self

    monkeypatch.setattr(provider, "ChatGoogleGenerativeAI", FakeChat)
    config = provider.ProviderConfig(
        model="gemini-test",
        api_key=SecretStr("secret"),
    )

    models = build_gemini_mas_models(config)

    assert isinstance(models, MASModels)
    assert models.router.schema is RouteDecision
    assert models.handoff_router.schema is HandoffDecision
    assert set(HandoffDecision.model_fields) == {"handoff", "reasoning"}
    assert models.planner.schema is Plan
    assert models.replanner.schema is ReplanDecision
    assert FakeChat.instances[0].schemas == [
        RouteDecision,
        HandoffDecision,
        Plan,
        ReplanDecision,
        AgentAnswer,
    ]


def test_gemini_builders_disable_sdk_retries_for_outer_rate_limit_policy(
    monkeypatch,
) -> None:
    constructor_kwargs = []

    class FakeChat:
        def __init__(self, **kwargs):
            constructor_kwargs.append(kwargs)

        def bind_tools(self, _tools):
            return self

        def with_structured_output(self, _schema):
            return self

        def with_retry(self, **_kwargs):
            return self

        def invoke(self, _payload):
            return AgentAnswer(answer="Готово", confidence=1.0, sources=[])

    monkeypatch.setattr(provider, "ChatGoogleGenerativeAI", FakeChat)
    config = provider.ProviderConfig(
        model="gemini-test",
        api_key=SecretStr("secret"),
    )

    build_gemini_plan_execute_models(config)
    build_gemini_react_models(config)
    build_gemini_mas_models(config)

    assert len(constructor_kwargs) == 3
    assert all(kwargs["retries"] == 1 for kwargs in constructor_kwargs)
