import pytest

from agent import build_graph, run_query
from provider import build_gemini_react_models, load_provider_config
from safety import RunConfig

pytestmark = pytest.mark.live


def test_live_react_query_uses_safe_domain_tool() -> None:
    provider_config = load_provider_config()
    if provider_config is None:
        pytest.skip("Live Gemini test requires provider configuration")

    agent_model, finalizer = build_gemini_react_models(provider_config)
    result = run_query(
        build_graph(agent_model, finalizer),
        "Скільки я витратив на Продукти у жовтні 2026?",
        RunConfig(timeout_seconds=120.0),
        "LIVE-REACT-SIMPLE",
    )

    assert result["status"] == "completed"
    assert "query_transactions" in result["tools_used"]
    assert result["final_answer"]["answer"]
