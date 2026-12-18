import pytest
from pydantic import SecretStr, ValidationError

from lre.config.settings import LRESettings, is_loopback_host
from lre.providers.factory import create_providers


def test_settings_use_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LRE_APP_NAME", raising=False)
    monkeypatch.delenv("LRE_ENVIRONMENT", raising=False)
    monkeypatch.delenv("LRE_HOST", raising=False)
    monkeypatch.delenv("LRE_PORT", raising=False)
    monkeypatch.delenv("LRE_LOG_LEVEL", raising=False)
    monkeypatch.delenv("LRE_API_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("LRE_CORS_ALLOWED_ORIGINS", raising=False)
    monkeypatch.delenv("LRE_MAX_REQUEST_BYTES", raising=False)
    monkeypatch.delenv("LRE_MAX_CONCURRENT_REQUESTS", raising=False)
    monkeypatch.delenv("LRE_PROVIDER_MAX_RESPONSE_BYTES", raising=False)

    settings = LRESettings()

    assert settings.app_name == "LLM Reliability Engine"
    assert settings.environment == "development"
    assert settings.port == 8000
    assert settings.log_level == "INFO"
    assert settings.host == "127.0.0.1"
    assert settings.api_auth_token is None
    assert settings.cors_allowed_origins == ()
    assert settings.max_request_bytes == 1_048_576
    assert settings.max_concurrent_requests == 16
    assert settings.provider_max_response_bytes == 10 * 1024 * 1024


def test_settings_read_prefixed_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LRE_APP_NAME", "Test Engine")
    monkeypatch.setenv("LRE_PORT", "9123")
    monkeypatch.setenv("LRE_PROVIDER_MAX_RESPONSE_BYTES", "2048")

    settings = LRESettings()

    assert settings.app_name == "Test Engine"
    assert settings.port == 9123
    assert settings.provider_max_response_bytes == 2048


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.0.2.10", "api.example.com"])
def test_remote_bind_requires_nonempty_bearer_token(host: str) -> None:
    with pytest.raises(ValidationError, match="LRE_API_AUTH_TOKEN"):
        LRESettings(host=host)

    settings = LRESettings(host=host, api_auth_token=SecretStr("server-token"))
    assert settings.api_auth_token is not None
    assert settings.api_auth_token.get_secret_value() == "server-token"


@pytest.mark.parametrize("host", ["127.0.0.1", "127.10.20.30", "::1", "localhost"])
def test_loopback_bind_does_not_require_auth(host: str) -> None:
    assert LRESettings(host=host).host == host
    assert is_loopback_host(host)


def test_cors_origins_reject_wildcard_and_non_loopback_http() -> None:
    with pytest.raises(ValidationError, match="Wildcard"):
        LRESettings(cors_allowed_origins=("*",))
    with pytest.raises(ValidationError, match="must use HTTPS"):
        LRESettings(cors_allowed_origins=("http://example.com",))

    settings = LRESettings(
        cors_allowed_origins=("http://localhost:3000", "https://app.example.com"),
    )
    assert len(settings.cors_allowed_origins) == 2


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_request_bytes", 0),
        ("max_concurrent_requests", 0),
        ("port", 0),
        ("port", 65536),
    ],
)
def test_server_limits_must_be_positive(field: str, value: int) -> None:
    with pytest.raises(ValidationError):
        LRESettings(**{field: value})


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
