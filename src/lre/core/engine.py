import logging
from collections.abc import Mapping

from lre.core.exceptions import (
    ModelRoutingError,
    ProviderError,
    ProviderFallbackError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from lre.core.models import (
    GenerateRequest,
    GenerateResponse,
    RoutingAttempt,
    RoutingDecision,
)
from lre.providers.base import ProviderAdapter
from lre.routing.router import ModelRouter

logger = logging.getLogger(__name__)


class ReliabilityEngine:
    def __init__(
        self,
        providers: Mapping[str, ProviderAdapter] | None = None,
        *,
        router: ModelRouter | None = None,
        max_fallbacks: int = 1,
    ) -> None:
        if max_fallbacks < 0:
            raise ValueError("max_fallbacks must be non-negative")
        self._providers = dict(providers or {})
        self._router = router
        self._max_fallbacks = max_fallbacks

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        if self._router is not None:
            return await self._generate_with_routing(request)

        provider_name = request.provider
        if provider_name is None:
            raise ProviderUnavailableError("A provider must be selected")

        provider = self._providers.get(provider_name)
        if provider is None:
            raise ProviderUnavailableError(f"Provider '{provider_name}' is not configured")

        return await provider.generate(request)

    async def _generate_with_routing(self, request: GenerateRequest) -> GenerateResponse:
        if self._router is None:
            raise ModelRoutingError("Model router is not configured")
        plan = self._router.plan(request, available_providers=self._providers)
        candidates = plan.candidates[: self._max_fallbacks + 1]
        attempts: list[RoutingAttempt] = []
        last_error: ProviderError | None = None

        logger.info(
            "routing.selected strategy=%s provider=%s model=%s reason=%s",
            plan.strategy.value,
            candidates[0].provider,
            candidates[0].model,
            plan.reason,
        )

        for profile in candidates:
            provider = self._providers[profile.provider]
            routed_request = request.model_copy(
                update={"provider": profile.provider, "model": profile.model}
            )
            try:
                response = await provider.generate(routed_request)
            except (
                ProviderUnavailableError,
                ProviderTimeoutError,
                ProviderRateLimitError,
            ) as exc:
                last_error = exc
                attempts.append(
                    RoutingAttempt(
                        provider=profile.provider,
                        model=profile.model,
                        outcome="failed",
                        failure_type=type(exc).__name__,
                    )
                )
                logger.warning(
                    "routing.attempt_failed provider=%s model=%s failure_type=%s",
                    profile.provider,
                    profile.model,
                    type(exc).__name__,
                )
                continue

            attempts.append(
                RoutingAttempt(
                    provider=profile.provider,
                    model=profile.model,
                    outcome="succeeded",
                )
            )
            decision = RoutingDecision(
                strategy=plan.strategy,
                selected_provider=profile.provider,
                selected_model=profile.model,
                reason=plan.reason,
                attempts=attempts,
            )
            return response.model_copy(update={"routing_decision": decision})

        if last_error is None:
            raise ModelRoutingError("Routing produced no provider attempts")
        if len(attempts) == 1:
            raise last_error
        raise ProviderFallbackError(
            f"All {len(attempts)} configured provider attempts failed"
        ) from last_error

    async def aclose(self) -> None:
        closed: set[int] = set()
        for provider in self._providers.values():
            provider_id = id(provider)
            if provider_id not in closed:
                await provider.aclose()
                closed.add(provider_id)
