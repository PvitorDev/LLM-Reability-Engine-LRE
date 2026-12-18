import pytest

from lre.core.exceptions import ModelRoutingError
from lre.core.models import GenerateRequest, Message, MessageRole, RoutingStrategy, TaskComplexity
from lre.routing import ModelProfile, ModelRouter


def _request(
    *,
    routing_strategy: RoutingStrategy = RoutingStrategy.COST,
    complexity: TaskComplexity = TaskComplexity.STANDARD,
    required_capabilities: frozenset[str] | set[str] = frozenset(),
    provider: str | None = None,
) -> GenerateRequest:
    return GenerateRequest(
        messages=[Message(role=MessageRole.USER, content="Compare these options")],
        routing_strategy=routing_strategy,
        complexity=complexity,
        required_capabilities=frozenset(required_capabilities),
        provider=provider,
    )


def _profile(
    provider: str,
    model: str,
    *,
    input_cost: float,
    output_cost: float,
    latency: float,
    tier: TaskComplexity = TaskComplexity.STANDARD,
    capabilities: frozenset[str] = frozenset(),
    enabled: bool = True,
) -> ModelProfile:
    return ModelProfile(
        provider=provider,
        model=model,
        pricing_version="test-v1",
        input_cost_per_million=input_cost,
        output_cost_per_million=output_cost,
        expected_latency_ms=latency,
        complexity_tier=tier,
        capabilities=capabilities,
        enabled=enabled,
    )


def test_router_selects_lowest_configured_cost_rate() -> None:
    router = ModelRouter(
        [
            _profile("openai", "premium", input_cost=8, output_cost=10, latency=500),
            _profile("ollama", "local", input_cost=0, output_cost=0, latency=1200),
        ]
    )

    plan = router.plan(_request(), available_providers={"openai", "ollama"})

    assert plan.candidates[0].model == "local"
    assert plan.reason == "lowest configured sum of input and output cost rates"


def test_router_selects_lowest_expected_latency() -> None:
    router = ModelRouter(
        [
            _profile("openai", "fast", input_cost=4, output_cost=4, latency=300),
            _profile("ollama", "slow", input_cost=0, output_cost=0, latency=1000),
        ]
    )

    plan = router.plan(
        _request(routing_strategy=RoutingStrategy.LATENCY),
        available_providers={"openai", "ollama"},
    )

    assert plan.candidates[0].model == "fast"


def test_router_filters_by_complexity_capabilities_and_availability() -> None:
    router = ModelRouter(
        [
            _profile("openai", "basic", input_cost=0, output_cost=0, latency=10),
            _profile(
                "ollama",
                "vision",
                input_cost=1,
                output_cost=1,
                latency=20,
                tier=TaskComplexity.COMPLEX,
                capabilities=frozenset({"vision"}),
            ),
        ]
    )

    plan = router.plan(
        _request(
            complexity=TaskComplexity.COMPLEX,
            required_capabilities={"vision"},
        ),
        available_providers={"ollama"},
    )

    assert [profile.model for profile in plan.candidates] == ["vision"]


def test_router_rejects_requests_with_no_eligible_model() -> None:
    router = ModelRouter(
        [_profile("ollama", "basic", input_cost=0, output_cost=0, latency=10)]
    )

    with pytest.raises(ModelRoutingError, match="No configured model"):
        router.plan(
            _request(provider="openai"),
            available_providers={"ollama"},
        )


def test_router_rejects_duplicate_provider_model_profiles() -> None:
    profile = _profile("ollama", "local", input_cost=0, output_cost=0, latency=10)

    with pytest.raises(ModelRoutingError, match="unique"):
        ModelRouter([profile, profile])
