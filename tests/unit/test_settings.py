import pytest

from lre.config.settings import LRESettings


def test_settings_use_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LRE_APP_NAME", raising=False)
    monkeypatch.delenv("LRE_ENVIRONMENT", raising=False)
    monkeypatch.delenv("LRE_PORT", raising=False)
    monkeypatch.delenv("LRE_LOG_LEVEL", raising=False)

    settings = LRESettings()

    assert settings.app_name == "LLM Reliability Engine"
    assert settings.environment == "development"
    assert settings.port == 8000
    assert settings.log_level == "INFO"


def test_settings_read_prefixed_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LRE_APP_NAME", "Test Engine")
    monkeypatch.setenv("LRE_PORT", "9123")

    settings = LRESettings()

    assert settings.app_name == "Test Engine"
    assert settings.port == 9123
