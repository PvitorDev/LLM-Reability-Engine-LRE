import asyncio
from collections.abc import AsyncGenerator
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from lre.api.app import create_app
from lre.config.settings import LRESettings
from lre.core.exceptions import ProviderUnavailableError
from lre.core.models import (
    ExecutionStatus,
    GenerateRequest,
    GenerateResponse,
    GenerateStreamEvent,
    Usage,
)
from lre.providers.base import ProviderAdapter


class APIProvider(ProviderAdapter):
    def __init__(self) -> None:
        self.closed = False
        self.error: Exception | None = None
        self.delay_seconds = 0.0
        self.active_calls = 0
        self.max_active_calls = 0

    @property
    def name(self) -> str:
        return "test"

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        self.active_calls += 1
        self.max_active_calls = max(self.max_active_calls, self.active_calls)
        try:
            if self.delay_seconds:
                await asyncio.sleep(self.delay_seconds)
            if self.error is not None:
                raise self.error
            return GenerateResponse(
                content="API response",
                provider=self.name,
                model=request.model or "test-model",
                status=ExecutionStatus.COMPLETED,
                usage=Usage(input_tokens=2, output_tokens=3),
            )
        finally:
            self.active_calls -= 1

    async def generate_stream(
        self,
        request: GenerateRequest,
    ) -> AsyncGenerator[GenerateStreamEvent]:
        if self.error is not None:
            raise self.error
        yield GenerateStreamEvent(
            event_type="chunk",
            provider=self.name,
            model=request.model or "test-model",
            content="Streamed",
        )
        yield GenerateStreamEvent(
            event_type="completed",
            provider=self.name,
            model=request.model or "test-model",
            usage=Usage(input_tokens=2, output_tokens=1),
        )

    async def aclose(self) -> None:
        self.closed = True


def test_generation_endpoints_use_server_providers_and_close_them() -> None:
    provider = APIProvider()
    app = create_app(
        LRESettings(),
        provider_factory=lambda _: {"test": provider},
    )

    with TestClient(app) as client:
        generated = client.post(
            "/generate",
            json={
                "provider": "test",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        streamed = client.post(
            "/generate/stream",
            json={
                "provider": "test",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )

        assert generated.status_code == 200
        assert generated.json()["content"] == "API response"
        assert streamed.status_code == 200
        assert streamed.headers["content-type"].startswith("text/event-stream")
        assert "event: chunk" in streamed.text
        assert "event: completed" in streamed.text

    assert provider.closed


def test_generation_api_rejects_unmodeled_provider_configuration() -> None:
    app = create_app(LRESettings(), provider_factory=lambda _: {})

    with TestClient(app) as client:
        response = client.post(
            "/generate",
            json={
                "provider": "test",
                "messages": [{"role": "user", "content": "Hello"}],
                "api_key": "client-value",
                "base_url": "https://attacker.example",
            },
        )

    assert response.status_code == 422


def test_generation_api_sanitizes_provider_failures() -> None:
    provider = APIProvider()
    provider.error = ProviderUnavailableError("sensitive provider diagnostics")
    app = create_app(
        LRESettings(),
        provider_factory=lambda _: {"test": provider},
    )

    with TestClient(app) as client:
        response = client.post(
            "/generate",
            json={
                "provider": "test",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        stream = client.post(
            "/generate/stream",
            json={
                "provider": "test",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )

    assert response.status_code == 502
    assert "sensitive provider diagnostics" not in response.text
    assert "event: error" in stream.text
    assert "sensitive provider diagnostics" not in stream.text


def test_remote_api_requires_configured_bearer_token() -> None:
    app = create_app(
        LRESettings(host="0.0.0.0", api_auth_token=SecretStr("server-token")),
        provider_factory=lambda _: {},
    )

    with TestClient(app) as client:
        missing = client.get("/health")
        unauthorized_generation = client.post(
            "/generate",
            json={
                "provider": "test",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        incorrect = client.get(
            "/health",
            headers={"Authorization": "Bearer incorrect"},
        )
        authorized = client.get(
            "/health",
            headers={"Authorization": "Bearer server-token"},
        )

    assert missing.status_code == 401
    assert unauthorized_generation.status_code == 401
    assert incorrect.status_code == 401
    assert authorized.status_code == 200
    assert "server-token" not in missing.text


def test_request_body_size_limit_rejects_oversized_payload() -> None:
    app = create_app(
        LRESettings(max_request_bytes=256),
        provider_factory=lambda _: {},
    )
    oversized_body = (
        '{"provider":"test","messages":[{"role":"user","content":"'
        + "secret prompt " * 40
        + '"}]}'
    )

    with TestClient(app) as client:
        response = client.post(
            "/generate",
            content=oversized_body,
            headers={"Content-Type": "application/json"},
        )

    assert response.status_code == 413
    assert "secret prompt" not in response.text


def test_request_body_size_limit_rejects_chunked_payload() -> None:
    app = create_app(
        LRESettings(max_request_bytes=256),
        provider_factory=lambda _: {},
    )
    body_chunks = iter(
        [
            b'{"provider":"test","messages":[{"role":"user","content":"',
            b"x" * 300,
            b'"}]}',
        ]
    )

    with TestClient(app) as client:
        response = client.post(
            "/generate",
            content=body_chunks,
            headers={"Content-Type": "application/json"},
        )

    assert response.status_code == 413


def test_cors_allows_only_configured_origins() -> None:
    app = create_app(
        LRESettings(cors_allowed_origins=("https://allowed.example",)),
        provider_factory=lambda _: {},
    )

    with TestClient(app) as client:
        allowed = client.options(
            "/generate",
            headers={
                "Origin": "https://allowed.example",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "authorization,content-type",
            },
        )
        rejected = client.options(
            "/generate",
            headers={
                "Origin": "https://untrusted.example",
                "Access-Control-Request-Method": "POST",
            },
        )

    assert allowed.status_code == 200
    assert allowed.headers["access-control-allow-origin"] == "https://allowed.example"
    assert rejected.status_code == 400
    assert "access-control-allow-origin" not in rejected.headers


def test_request_validation_errors_do_not_echo_submitted_content(
    caplog: pytest.LogCaptureFixture,
) -> None:
    app = create_app(LRESettings(), provider_factory=lambda _: {})

    with TestClient(app) as client:
        response = client.post(
            "/generate",
            json={
                "provider": "test",
                "messages": [{"role": "invalid", "content": "sensitive prompt"}],
            },
        )

    assert response.status_code == 422
    assert response.json() == {"detail": "Invalid request"}
    assert "sensitive prompt" not in caplog.text


def test_api_limits_concurrent_provider_calls() -> None:
    provider = APIProvider()
    provider.delay_seconds = 0.05
    app = create_app(
        LRESettings(max_concurrent_requests=1),
        provider_factory=lambda _: {"test": provider},
    )
    barrier = Barrier(2)

    def generate() -> int:
        barrier.wait()
        response = client.post(
            "/generate",
            json={
                "provider": "test",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        return response.status_code

    with TestClient(app) as client, ThreadPoolExecutor(max_workers=2) as executor:
        statuses = list(executor.map(lambda _: generate(), range(2)))

    assert statuses == [200, 200]
    assert provider.max_active_calls == 1


def test_unexpected_api_errors_are_sanitized_when_debug_is_enabled() -> None:
    provider = APIProvider()
    provider.error = RuntimeError("private internal details")
    app = create_app(
        LRESettings(debug=True),
        provider_factory=lambda _: {"test": provider},
    )

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(
            "/generate",
            json={
                "provider": "test",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        stream = client.post(
            "/generate/stream",
            json={
                "provider": "test",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error"}
    assert "private internal details" not in response.text
    assert "event: error" in stream.text
    assert "private internal details" not in stream.text


@pytest.mark.parametrize("endpoint", ["/generate", "/generate/stream"])
def test_api_model_policy(endpoint: str) -> None:
    provider = APIProvider()
    with TestClient(
        create_app(LRESettings(), provider_factory=lambda _: {"test": provider})
    ) as client:
        body = {"provider": "test", "messages": [{"role": "user", "content": "x"}]}
        for extra in [
            {"model": "unknown"},
            {"required_capabilities": ["absent"]},
            {"complexity": "simple"},
            {"routing_strategy": "cost"},
        ]:
            assert client.post(endpoint, json={**body, **extra}).status_code == 422
        assert provider.max_active_calls == 0


def test_auth_precedes_validation_and_covers_docs() -> None:
    settings = LRESettings(api_auth_token=SecretStr("server-token"))
    with TestClient(create_app(settings, provider_factory=lambda _: {})) as client:
        assert client.post("/generate", json={}).status_code == 401
        for path in ["/docs", "/redoc", "/openapi.json"]:
            assert client.get(path).status_code == 401
            assert (
                client.get(path, headers={"Authorization": "Bearer server-token"}).status_code
                == 200
            )


@pytest.mark.parametrize("endpoint", ["/generate", "/generate/stream"])
def test_queue_timeout_before_response(endpoint: str) -> None:
    settings = LRESettings(max_concurrent_requests=1, queue_timeout_seconds=0.02)
    app = create_app(settings, provider_factory=lambda _: {"test": APIProvider()})
    with TestClient(app) as client:
        assert client.portal
        semaphore = app.state.lre_request_semaphore
        client.portal.call(semaphore.acquire)
        client.portal.call(asyncio.get_running_loop).call_soon_threadsafe(
            lambda: asyncio.get_running_loop().call_later(0.15, semaphore.release)
        )
        response = client.post(
            endpoint, json={"provider": "test", "messages": [{"role": "user", "content": "x"}]}
        )
        assert response.status_code == 503


def test_generation_deadline_when_mounted() -> None:
    from fastapi import FastAPI

    provider = APIProvider()
    provider.delay_seconds = 0.15
    api = create_app(
        LRESettings(request_timeout_seconds=0.02), provider_factory=lambda _: {"test": provider}
    )
    parent = FastAPI()
    parent.mount("/lre", api)
    with TestClient(api), TestClient(parent) as client:
        response = client.post(
            "/lre/generate",
            json={"provider": "test", "messages": [{"role": "user", "content": "x"}]},
        )
        assert response.status_code == 504
        assert provider.active_calls == 0


def test_configured_model_can_be_omitted_or_selected() -> None:
    provider = APIProvider()
    with TestClient(
        create_app(
            LRESettings(ollama_model="configured"), provider_factory=lambda _: {"ollama": provider}
        )
    ) as client:
        body = {"provider": "ollama", "messages": [{"role": "user", "content": "x"}]}
        assert client.post("/generate", json=body).json()["model"] == "configured"
        assert client.post("/generate", json={**body, "model": "configured"}).status_code == 200
        assert client.post("/generate", json={**body, "model": "different"}).status_code == 422


def test_full_queue_rejects_before_parsing() -> None:
    app = create_app(
        LRESettings(max_concurrent_requests=1, max_queued_requests=0),
        provider_factory=lambda _: {"test": APIProvider()},
    )
    with TestClient(app) as client:
        assert client.portal
        semaphore = app.state.lre_request_semaphore
        client.portal.call(semaphore.acquire)
        try:
            assert client.post("/generate", json={}).status_code == 503
        finally:
            client.portal.call(semaphore.release)


def test_operational_queue_metrics() -> None:
    from lre.observability import NullTracer

    events = []

    class Meter(NullTracer):
        def record_metric(self, name, value, attributes):
            events.append((name, value, attributes))

    app = create_app(
        LRESettings(max_concurrent_requests=1, queue_timeout_seconds=0.02),
        provider_factory=lambda _: {"test": APIProvider()},
        tracer=Meter(),
    )
    body = {"provider": "test", "messages": [{"role": "user", "content": "sensitive"}]}
    with TestClient(app) as client:
        assert client.portal
        semaphore = app.state.lre_request_semaphore
        client.portal.call(semaphore.acquire)
        try:
            assert client.post("/generate", json=body).status_code == 503
        finally:
            client.portal.call(semaphore.release)
        assert client.post("/generate", json=body).status_code == 200
    assert [v for n, v, _ in events if n == "lre.queue.depth"] == [1, -1]
    assert any(n == "lre.queue.wait.duration" and v > 0 for n, v, _ in events)
    assert any(n == "lre.requests.rejected" for n, _, _ in events)
    assert "sensitive" not in repr(events)


def test_api_breaker_is_opt_in() -> None:
    provider = APIProvider()
    provider.error = ProviderUnavailableError("offline")
    settings = LRESettings(circuit_breaker={"failure_threshold": 1})
    app = create_app(settings, provider_factory=lambda _: {"test": provider})
    body = {"provider": "test", "messages": [{"role": "user", "content": "hi"}]}
    with TestClient(app) as client:
        assert client.post("/generate", json=body).status_code == 502
        provider.error = None
        assert client.post("/generate", json=body).status_code == 503
