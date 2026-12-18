from collections.abc import Collection
from dataclasses import dataclass

from lre.core.exceptions import ModelRoutingError
from lre.core.models import GenerateRequest, RoutingStrategy, TaskComplexity
from lre.routing.models import ModelProfile

_COMPLEXITY_RANK = {
    TaskComplexity.SIMPLE: 0,
    TaskComplexity.STANDARD: 1,
    TaskComplexity.COMPLEX: 2,
}


@dataclass(frozen=True)
class RoutePlan:
    candidates: tuple[ModelProfile, ...]
    strategy: RoutingStrategy
    reason: str


class ModelRouter:
    def __init__(self, profiles: Collection[ModelProfile]) -> None:
        self._profiles = tuple(profiles)
        if not self._profiles:
            raise ModelRoutingError("At least one model profile is required")

        identifiers = [(profile.provider, profile.model) for profile in self._profiles]
        if len(identifiers) != len(set(identifiers)):
            raise ModelRoutingError("Model profiles must have unique provider/model pairs")

    def plan(
        self,
        request: GenerateRequest,
        *,
        available_providers: Collection[str],
    ) -> RoutePlan:
        available = set(available_providers)
        candidates = [
            profile
            for profile in self._profiles
            if profile.enabled
            and profile.provider in available
            and (request.provider is None or profile.provider == request.provider)
            and (request.model is None or profile.model == request.model)
            and _COMPLEXITY_RANK[profile.complexity_tier]
            >= _COMPLEXITY_RANK[request.complexity]
            and request.required_capabilities.issubset(profile.capabilities)
        ]
        if not candidates:
            raise ModelRoutingError(
                "No configured model matches the requested provider, model, "
                "complexity, capabilities, and availability constraints"
            )

        if request.routing_strategy is RoutingStrategy.COST:
            candidates.sort(
                key=lambda profile: (
                    profile.input_cost_per_million + profile.output_cost_per_million,
                    profile.expected_latency_ms,
                    profile.provider,
                    profile.model,
                )
            )
            reason = "lowest configured sum of input and output cost rates"
        else:
            candidates.sort(
                key=lambda profile: (
                    profile.expected_latency_ms,
                    profile.input_cost_per_million + profile.output_cost_per_million,
                    profile.provider,
                    profile.model,
                )
            )
            reason = "lowest configured expected latency"

        return RoutePlan(
            candidates=tuple(candidates),
            strategy=request.routing_strategy,
            reason=reason,
        )
