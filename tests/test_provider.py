from pydantic import SecretStr

from provider import (
    ProviderConfig,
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
