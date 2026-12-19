from __future__ import annotations

import ipaddress
from functools import lru_cache
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from lre.core.circuit import CircuitBreakerPolicy


def is_loopback_host(host: str) -> bool:
    normalized_host = host.strip().rstrip(".").lower()
    if normalized_host == "localhost":
        return True
    try:
        return ipaddress.ip_address(normalized_host).is_loopback
    except ValueError:
        return False


class LRESettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="LRE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "LLM Reliability Engine"
    environment: str = "development"
    debug: bool = False
    otel_enabled: bool = False
    circuit_breaker: CircuitBreakerPolicy | None = None
    host: str = Field(default="127.0.0.1", min_length=1)
    port: int = Field(default=8000, gt=0, le=65535)
    log_level: str = "INFO"
    api_auth_token: SecretStr | None = None
    cors_allowed_origins: tuple[str, ...] = ()
    max_request_bytes: int = Field(default=1_048_576, gt=0)
    queue_timeout_seconds: float = Field(default=5, gt=0, allow_inf_nan=False)
    request_timeout_seconds: float = Field(default=30, gt=0, allow_inf_nan=False)
    max_queued_requests: int = Field(default=32, ge=0)
    max_concurrent_requests: int = Field(default=16, gt=0)
    anthropic_api_key: SecretStr | None = None
    anthropic_model: str | None = None
    gemini_api_key: SecretStr | None = None
    gemini_model: str | None = None
    openai_api_key: SecretStr | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str | None = None
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str | None = None
    provider_timeout_seconds: float = Field(default=30.0, gt=0)
    provider_max_response_bytes: int = Field(default=10 * 1024 * 1024, gt=0)

    @field_validator("cors_allowed_origins")
    @classmethod
    def validate_cors_origins(cls, origins: tuple[str, ...]) -> tuple[str, ...]:
        for origin in origins:
            if origin == "*":
                raise ValueError("Wildcard CORS origins are not allowed")
            try:
                parsed = urlsplit(origin)
                hostname = parsed.hostname
                port = parsed.port
            except ValueError as exc:
                raise ValueError("CORS origins must be valid HTTP(S) origins") from exc
            if (
                parsed.scheme not in {"http", "https"}
                or hostname is None
                or parsed.username is not None
                or parsed.password is not None
                or parsed.path not in {"", "/"}
                or parsed.query
                or parsed.fragment
                or (port is not None and not 1 <= port <= 65535)
            ):
                raise ValueError("CORS origins must contain only an HTTP(S) origin")
            if parsed.scheme == "http" and not is_loopback_host(hostname):
                raise ValueError("Non-loopback CORS origins must use HTTPS")
        return origins

    @model_validator(mode="after")
    def require_auth_for_remote_bind(self) -> LRESettings:
        if not is_loopback_host(self.host):
            token = (
                self.api_auth_token.get_secret_value().strip()
                if self.api_auth_token is not None
                else ""
            )
            if not token:
                raise ValueError(
                    "LRE_API_AUTH_TOKEN is required when LRE_HOST is not loopback"
                )
        return self


@lru_cache
def get_settings() -> LRESettings:
    return LRESettings()
