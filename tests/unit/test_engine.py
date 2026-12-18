import pytest

from lre.core.engine import ReliabilityEngine
from lre.core.exceptions import ProviderAuthenticationError, ProviderUnavailableError
from lre.core.models import (
    ExecutionStatus,
    GenerateRequest,
    GenerateResponse,
    Message,
    MessageRole,
    Usage,
)
from lre.providers.base import ProviderAdapter
from lre.routing import ModelProfile, ModelRouter


class FakeProvider(ProviderAdapter):
    def __init__(self, provider_name: str, error: Exception | None = None) -> None:
        self._provider_name = provider_name
        self.error = error
        self.calls = 0

    @property
    def name(self) -> str:
        return self._provider_name

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return GenerateResponse(
            content="Generated",
            provider=self.name,
            model=request.model or "test-model",
            status=ExecutionStatus.COMPLETED,
            usage=Usage(),
        )


def _profile(provider: str, model: str, cost: float) -> ModelProfile:
    return ModelProfile(
        provider=provider,
        model=model,
        input_cost_per_million=cost,
        output_cost_per_million=cost,
        expected_latency_ms=100,
    )


@pytest.mark.asyncio
async def test_engine_requires_a_selected_provider() -> None:
    engine = ReliabilityEngine()
    request = GenerateRequest(
        messages=[Message(role=MessageRole.USER, content="Hello")],
    )

    with pytest.raises(ProviderUnavailableError):
        await engine.generate(request)


@pytest.mark.asyncio
async def test_engine_rejects_unknown_provider() -> None:
    engine = ReliabilityEngine()
    request = GenerateRequest(
        provider="unknown",
        messages=[Message(role=MessageRole.USER, content="Hello")],
    )

    with pytest.raises(ProviderUnavailableError, match="unknown"):
        await engine.generate(request)


@pytest.mark.asyncio
async def test_engine_falls_back_to_next_ranked_provider() -> None:
    unavailable = FakeProvider("first", ProviderUnavailableError("offline"))
    available = FakeProvider("second")
    router = ModelRouter(
        [
            _profile("first", "cheap", 0),
            _profile("second", "backup", 1),
        ]
    )
    engine = ReliabilityEngine(
        {"first": unavailable, "second": available},
        router=router,
    )
    request = GenerateRequest(
        messages=[Message(role=MessageRole.USER, content="Hello")],
    )

    response = await engine.generate(request)

    assert response.provider == "second"
    assert response.model == "backup"
    assert response.routing_decision is not None
    assert response.routing_decision.selected_provider == "second"
    assert [attempt.outcome for attempt in response.routing_decision.attempts] == [
        "failed",
        "succeeded",
    ]
    assert unavailable.calls == 1
    assert available.calls == 1


@pytest.mark.asyncio
async def test_engine_does_not_fallback_after_authentication_failure() -> None:
    rejected = FakeProvider("first", ProviderAuthenticationError("rejected"))
    backup = FakeProvider("second")
    router = ModelRouter(
        [
            _profile("first", "cheap", 0),
            _profile("second", "backup", 1),
        ]
    )
    engine = ReliabilityEngine(
        {"first": rejected, "second": backup},
        router=router,
    )
    request = GenerateRequest(
        messages=[Message(role=MessageRole.USER, content="Hello")],
    )

    with pytest.raises(ProviderAuthenticationError):
        await engine.generate(request)

    assert rejected.calls == 1
    assert backup.calls == 0
