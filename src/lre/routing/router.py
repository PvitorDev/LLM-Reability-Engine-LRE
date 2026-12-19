from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from decimal import Decimal

from lre.core.exceptions import GuardrailConfigurationError, ModelRoutingError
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
    estimates: dict[ModelProfile, tuple[int, Decimal]] = field(default_factory=dict)

    def reason_for(self, profile: ModelProfile) -> str:
        if profile not in self.estimates:
            return self.reason
        _, cost = self.estimates[profile]
        return f"{self.reason} (USD {cost:f}, pricing {profile.pricing_version})"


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
        input_token_counter: Callable[[GenerateRequest], int] | None = None,
        remaining_tokens: int | None = None,
        remaining_cost: Decimal | None = None,
    ) -> RoutePlan:
        available = set(available_providers)
        candidates = [
            profile
            for profile in self._profiles
            if profile.enabled
            and profile.provider in available
            and (request.provider is None or profile.provider == request.provider)
            and (request.model is None or profile.model == request.model)
            and _COMPLEXITY_RANK[profile.complexity_tier] >= _COMPLEXITY_RANK[request.complexity]
            and request.required_capabilities.issubset(profile.capabilities)
        ]
        if not candidates:
            raise ModelRoutingError(
                "No configured model matches the requested provider, model, "
                "complexity, capabilities, and availability constraints"
            )

        estimates: dict[ModelProfile, tuple[int, Decimal]] = {}
        if request.routing_strategy is RoutingStrategy.ESTIMATED_COST:
            if request.max_tokens is None:
                raise ModelRoutingError("Estimated cost requires an output token limit")
            feasible = []
            truncated: set[ModelProfile] = set()
            for profile in candidates:
                routed = request.model_copy(
                    update={"provider": profile.provider, "model": profile.model}
                )
                inputs = (
                    input_token_counter(routed)
                    if input_token_counter is not None
                    else sum(len(m.content.encode("utf-8")) + 3 for m in routed.messages)
                )
                if type(inputs) is not int or inputs < 0:
                    raise GuardrailConfigurationError("Invalid input token count")
                base = Decimal(str(profile.input_cost_per_million)) * inputs
                rate = Decimal(str(profile.output_cost_per_million))
                estimates[profile] = inputs, (base + rate * request.max_tokens) / 1_000_000
                if remaining_tokens is not None and inputs >= remaining_tokens:
                    continue
                if remaining_cost is not None and base + rate > remaining_cost * 1_000_000:
                    continue
                if (
                    remaining_tokens is not None and inputs + request.max_tokens > remaining_tokens
                ) or (remaining_cost is not None and estimates[profile][1] > remaining_cost):
                    truncated.add(profile)
                feasible.append(profile)
            candidates = feasible or candidates
            candidates.sort(
                key=lambda p: (
                    p in truncated,
                    estimates[p][1],
                    p.expected_latency_ms,
                    p.provider,
                    p.model,
                )
            )
            reason = "estimated cost for requested token budget"
        elif request.routing_strategy is RoutingStrategy.COST:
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
            estimates=estimates,
        )
