import asyncio
import logging
from collections.abc import Mapping

from lre.core.exceptions import (
    ExecutionTimeoutError,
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
from lre.guardrails import ExecutionGuardrails, GuardrailExecution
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
        guardrails: ExecutionGuardrails | None = None,
    ) -> None:
        if max_fallbacks < 0:
            raise ValueError("max_fallbacks must be non-negative")
        self._providers = dict(providers or {})
        self._router = router
        self._max_fallbacks = max_fallbacks
        self._guardrails = guardrails or ExecutionGuardrails()

    async def generate(
        self,
        request: GenerateRequest,
        *,
        execution: GuardrailExecution | None = None,
    ) -> GenerateResponse:
        active_execution = execution or self._guardrails.begin()
        task = asyncio.current_task()
        if task is not None:
            active_execution.register_task(task)
        try:
            guarded_request = active_execution.start_iteration(request)
            timeout = asyncio.timeout(active_execution.policy.timeout_seconds)
            try:
                async with timeout:
                    if self._router is not None:
                        return await self._generate_with_routing(
                            guarded_request,
                            active_execution,
                        )

                    provider_name = guarded_request.provider
                    if provider_name is None:
                        raise ProviderUnavailableError("A provider must be selected")

                    provider = self._providers.get(provider_name)
                    if provider is None:
                        raise ProviderUnavailableError(
                            f"Provider '{provider_name}' is not configured"
                        )

                    active_execution.require_cost_tracking(None)
                    active_execution.before_provider_call()
                    response = await provider.generate(guarded_request)
                    active_execution.record_usage(response.usage, None)
                    return response
            except TimeoutError:
                if not timeout.expired():
                    raise
                active_execution.block(
                    "timeout",
                    "Execution timed out",
                    error_type=ExecutionTimeoutError,
                )
            except asyncio.CancelledError:
                active_execution.interrupt("Execution cancelled")
                raise
        finally:
            if task is not None:
                active_execution.unregister_task(task)

    async def _generate_with_routing(
        self,
        request: GenerateRequest,
        execution: GuardrailExecution,
    ) -> GenerateResponse:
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
                execution.require_cost_tracking(profile)
                execution.before_provider_call()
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

            execution.record_usage(response.usage, profile)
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
