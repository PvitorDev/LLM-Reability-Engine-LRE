import pytest
from pydantic import SecretStr

from lre.config.settings import LRESettings
from lre.providers.factory import create_providers


def test_settings_use_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LRE_APP_NAME", raising=False)
    monkeypatch.delenv("LRE_ENVIRONMENT", raising=False)
    monkeypatch.delenv("LRE_PORT", raising=False)
    monkeypatch.delenv("LRE_LOG_LEVEL", raising=False)
    monkeypatch.delenv("LRE_PROVIDER_MAX_RESPONSE_BYTES", raising=False)

    settings = LRESettings()

    assert settings.app_name == "LLM Reliability Engine"
    assert settings.environment == "development"
    assert settings.port == 8000
    assert settings.log_level == "INFO"
    assert settings.provider_max_response_bytes == 10 * 1024 * 1024


def test_settings_read_prefixed_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LRE_APP_NAME", "Test Engine")
    monkeypatch.setenv("LRE_PORT", "9123")
    monkeypatch.setenv("LRE_PROVIDER_MAX_RESPONSE_BYTES", "2048")

    settings = LRESettings()

    assert settings.app_name == "Test Engine"
    assert settings.port == 9123
    assert settings.provider_max_response_bytes == 2048


@pytest.mark.asyncio
async def test_provider_factory_only_configures_openai_with_a_nonempty_key() -> None:
    without_openai = create_providers(LRESettings(openai_api_key=None))
    with_openai = create_providers(
        LRESettings(openai_api_key=SecretStr("test-key"))
    )

    assert set(without_openai) == {"ollama"}
    assert set(with_openai) == {"ollama", "openai"}

    await without_openai["ollama"].aclose()
    await with_openai["ollama"].aclose()
    await with_openai["openai"].aclose()
