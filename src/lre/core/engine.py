from __future__ import annotations

import asyncio
import json
import logging
import time
import weakref
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import aclosing, asynccontextmanager
from decimal import Decimal
from typing import TYPE_CHECKING, ParamSpec, TypeVar
from uuid import uuid4

from lre.core.circuit import CircuitBreakerPolicy, CircuitBreakers
from lre.core.exceptions import (
    ExecutionTimeoutError,
    GuardrailConfigurationError,
    ModelRoutingError,
    ProviderError,
    ProviderFallbackError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from lre.core.models import (
    GenerateRequest,
    GenerateResponse,
    GenerateStreamEvent,
    RoutingAttempt,
    RoutingDecision,
    RoutingStrategy,
)
from lre.guardrails import ExecutionGuardrails, GuardrailExecution
from lre.observability import Tracer
from lre.observability.operations import Operations
from lre.providers.base import ProviderAdapter
from lre.routing.models import ModelProfile
from lre.routing.router import ModelRouter, RoutePlan

if TYPE_CHECKING:
    from lre.context import ContextManager, _PendingTurn
    from lre.retrieval import ContextPolicy

_P = ParamSpec("_P")
_T = TypeVar("_T")
logger = logging.getLogger(__name__)


class ReliabilityEngine:
    def __init__(
        self,
        providers: Mapping[str, ProviderAdapter] | None = None,
        *,
        router: ModelRouter | None = None,
        max_fallbacks: int = 1,
        guardrails: ExecutionGuardrails | None = None,
        context_manager: ContextManager | None = None,
        input_token_counter: Callable[[GenerateRequest], int] | None = None,
        tracer: Tracer | None = None,
        circuit_breaker: CircuitBreakerPolicy | None = None,
        clock: Callable[[], float] = time.monotonic,
        include_content_in_traces: bool = False,
    ) -> None:
        if max_fallbacks < 0:
            raise ValueError("max_fallbacks must be non-negative")
        self._providers = dict(providers or {})
        self._router = router
        self._input_token_counter = input_token_counter
        self._max_fallbacks = max_fallbacks
        self._guardrails = guardrails or ExecutionGuardrails()
        self._context_manager = context_manager
        self._operations = Operations(tracer)
        self._circuits = CircuitBreakers(circuit_breaker, clock, self._operations)
        self._include_content_in_traces = include_content_in_traces
        self._context_locks: weakref.WeakValueDictionary[
            tuple[str, str],
            asyncio.Lock,
        ] = weakref.WeakValueDictionary()

    def _plan(
        self, router: ModelRouter, request: GenerateRequest, execution: GuardrailExecution
    ) -> RoutePlan:
        if request.routing_strategy is not RoutingStrategy.ESTIMATED_COST:
            return router.plan(request, available_providers=self._providers)
        tokens, cost = execution.remaining_budget()
        if cost is not None and self._input_token_counter is None:
            raise GuardrailConfigurationError("Cost limits require input_token_counter")
        return router.plan(
            request,
            available_providers=[
                key
                for key, provider in self._providers.items()
                if self._circuits.available(provider.name)
            ],
            input_token_counter=self._input_token_counter,
            remaining_tokens=tokens,
            remaining_cost=cost,
        )

    def _reserve(
        self,
        execution: GuardrailExecution,
        request: GenerateRequest,
        profile: ModelProfile | None,
        plan: RoutePlan | None = None,
    ) -> tuple[GenerateRequest, tuple[int, Decimal]]:
        if plan is not None and profile is not None and profile in plan.estimates:
            inputs = plan.estimates[profile][0]
        elif self._input_token_counter is None:
            if execution.policy.max_cost_usd is not None:
                raise GuardrailConfigurationError("Cost limits require input_token_counter")
            inputs = sum(len(m.content.encode("utf-8")) + 3 for m in request.messages)
        else:
            inputs = self._input_token_counter(request)
        return execution.reserve_call(request, profile, inputs)

    async def generate_stream(
        self,
        request: GenerateRequest,
        *,
        execution: GuardrailExecution | None = None,
        tenant_id: str | None = None,
        session_id: str | None = None,
        context_max_tokens: int | None = None,
        context_policy: ContextPolicy | None = None,
    ) -> AsyncGenerator[GenerateStreamEvent]:
        if (
            tenant_id is None
            and session_id is None
            and context_max_tokens is None
            and context_policy is None
        ):
            async with aclosing(self._generate_stream(request, execution=execution)) as events:
                async for event in events:
                    yield event
            return
        if tenant_id is None or session_id is None or context_max_tokens is None:
            raise ValueError("Session identifiers and context_max_tokens are required")
        key = (tenant_id, session_id)
        active = execution or self._guardrails.begin()
        async with self._session_scope(key, active):
            turn = await self._prepare_context(request, key, context_max_tokens, context_policy)
            prepared = GenerateRequest.model_validate(
                {**request.model_dump(), "messages": turn.window.messages}
            )
            parts: list[str] = []
            terminal = None
            async with aclosing(self._generate_stream(prepared, execution=active)) as events:
                async for event in events:
                    if event.event_type == "completed":
                        terminal = event
                        break
                    if event.content:
                        parts.append(event.content)
                    yield event
            if terminal is None:
                raise ProviderResponseError("Incomplete session stream")
            await self._commit_context(turn, "".join(parts))
        yield terminal

    async def _generate_stream(
        self,
        request: GenerateRequest,
        *,
        execution: GuardrailExecution | None = None,
    ) -> AsyncGenerator[GenerateStreamEvent]:
        with (
            self._operations.request("generate_stream"),
            self._operations.start_span("lre.generate_stream") as span,
        ):
            span.set_attribute("lre.operation", "generate_stream")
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
                            events = self._generate_stream_with_routing(
                                guarded_request,
                                active_execution,
                            )
                            async with aclosing(events):
                                async for event in events:
                                    yield event
                        else:
                            provider_name = guarded_request.provider
                            if provider_name is None:
                                raise ProviderUnavailableError("A provider must be selected")
                            provider = self._providers.get(provider_name)
                            if provider is None:
                                raise ProviderUnavailableError(
                                    f"Provider '{provider_name}' is not configured"
                                )
                            with self._circuits.attempt(provider.name):
                                active_execution.require_cost_tracking(None)
                                guarded_request, reservation = self._reserve(
                                    active_execution, guarded_request, None
                                )
                                completed = False
                                events = self._call_provider_stream(
                                    provider,
                                    guarded_request,
                                )
                                async with aclosing(events):
                                    async for event in events:
                                        if event.event_type == "completed":
                                            if event.usage is None:
                                                raise ProviderResponseError(
                                                    "Provider stream completed without usage"
                                                )
                                            self._operations.usage(event.usage, None)
                                            active_execution.record_usage(
                                                event.usage, None, reservation
                                            )
                                            completed = True
                                            break
                                        yield event
                                if not completed:
                                    raise ProviderResponseError(
                                        "Provider stream ended without a completion event"
                                    )
                            yield event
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
            except Exception as exc:
                span.set_error(type(exc).__name__)
                raise
            finally:
                if task is not None:
                    active_execution.unregister_task(task)

    async def generate(
        self,
        request: GenerateRequest,
        *,
        execution: GuardrailExecution | None = None,
        tenant_id: str | None = None,
        session_id: str | None = None,
        context_max_tokens: int | None = None,
        context_policy: ContextPolicy | None = None,
    ) -> GenerateResponse:
        with (
            self._operations.request("generate"),
            self._operations.start_span("lre.generate") as span,
        ):
            span.set_attribute("lre.operation", "generate")
            try:
                return await self._generate_with_context(
                    request,
                    execution=execution,
                    tenant_id=tenant_id,
                    session_id=session_id,
                    context_policy=context_policy,
                    context_max_tokens=context_max_tokens,
                )
            except Exception as exc:
                span.set_error(type(exc).__name__)
                raise

    async def _generate_with_context(
        self,
        request: GenerateRequest,
        *,
        execution: GuardrailExecution | None,
        tenant_id: str | None,
        session_id: str | None,
        context_max_tokens: int | None,
        context_policy: ContextPolicy | None,
    ) -> GenerateResponse:
        context_values = (tenant_id, session_id, context_max_tokens)
        if context_policy is None and all(value is None for value in context_values):
            return await self._generate(request, execution=execution)
        if any(value is None for value in context_values):
            raise ValueError(
                "tenant_id, session_id, and context_max_tokens must be provided together"
            )
        if self._context_manager is None:
            raise ValueError("A context_manager is required for session context")
        if tenant_id is None or session_id is None or context_max_tokens is None:
            raise ValueError("Context settings are incomplete")

        key = (tenant_id, session_id)
        active = execution or self._guardrails.begin()
        async with self._session_scope(key, active):
            return await self._generate(
                request,
                execution=active,
                context_key=key,
                context_max_tokens=context_max_tokens,
                context_policy=context_policy,
            )

    @asynccontextmanager
    async def _session_scope(
        self, key: tuple[str, str], active: GuardrailExecution
    ) -> AsyncGenerator[None]:
        if self._context_manager is None:
            raise ValueError("A context_manager is required for session context")
        context_lock = self._context_locks.setdefault(key, asyncio.Lock())
        timeout = asyncio.timeout(active.policy.timeout_seconds)
        try:
            async with timeout, context_lock:
                manager = self._context_manager
                manager.start_cleanup()
                lease = uuid4().hex if manager.tracks_idle_sessions else None
                try:
                    if lease is not None:
                        await self._run_in_thread(
                            manager._protect, key, lease, active.policy.timeout_seconds
                        )
                    yield
                finally:
                    if lease is not None:
                        await self._run_in_thread(manager._release, key, lease)
        except TimeoutError:
            if not timeout.expired():
                raise
            active.block("timeout", "Session execution timed out", error_type=ExecutionTimeoutError)

    async def _generate(
        self,
        request: GenerateRequest,
        *,
        execution: GuardrailExecution | None,
        context_key: tuple[str, str] | None = None,
        context_max_tokens: int | None = None,
        context_policy: ContextPolicy | None = None,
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
                    turn = None
                    if context_key is not None:
                        turn = await self._prepare_context(
                            guarded_request,
                            context_key,
                            context_max_tokens,
                            context_policy,
                        )
                        guarded_request = GenerateRequest.model_validate(
                            {**guarded_request.model_dump(), "messages": turn.window.messages}
                        )
                    if self._router is not None:
                        response = await self._generate_with_routing(
                            guarded_request,
                            active_execution,
                        )
                    else:
                        provider_name = guarded_request.provider
                        if provider_name is None:
                            raise ProviderUnavailableError("A provider must be selected")

                        provider = self._providers.get(provider_name)
                        if provider is None:
                            raise ProviderUnavailableError(
                                f"Provider '{provider_name}' is not configured"
                            )

                        with self._circuits.attempt(provider.name):
                            active_execution.require_cost_tracking(None)
                            guarded_request, reservation = self._reserve(
                                active_execution, guarded_request, None
                            )
                            response = await self._call_provider(provider, guarded_request)
                        self._operations.usage(response.usage, None)
                        active_execution.record_usage(response.usage, None, reservation)

                    if turn is not None:
                        await self._commit_context(turn, response.content)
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

    async def _commit_context(self, turn: _PendingTurn, content: str) -> None:
        manager = self._context_manager
        if manager is None:
            raise ValueError("Context manager is required")
        if manager.uses_persistent_store:
            await self._run_in_thread(manager._finish_turn, turn, content)
        else:
            manager._finish_turn(turn, content)

    async def _prepare_context(
        self,
        request: GenerateRequest,
        context_key: tuple[str, str],
        max_tokens: int | None,
        policy: ContextPolicy | None,
    ) -> _PendingTurn:
        if self._context_manager is None or max_tokens is None:
            raise ValueError("Context settings are incomplete")
        prepare = self._context_manager._prepare_turn
        if self._context_manager.uses_persistent_store or policy is not None:
            window = await self._run_in_thread(
                prepare,
                *context_key,
                tuple(request.messages),
                max_tokens=max_tokens,
                policy=policy,
            )
        else:
            window = prepare(
                *context_key,
                tuple(request.messages),
                max_tokens=max_tokens,
                policy=policy,
            )
        return window

    @staticmethod
    async def _run_in_thread(
        function: Callable[_P, _T],
        *args: _P.args,
        **kwargs: _P.kwargs,
    ) -> _T:
        operation = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
        try:
            return await asyncio.shield(operation)
        except asyncio.CancelledError:
            await asyncio.shield(operation)
            raise

    async def _generate_with_routing(
        self,
        request: GenerateRequest,
        execution: GuardrailExecution,
    ) -> GenerateResponse:
        if self._router is None:
            raise ModelRoutingError("Model router is not configured")
        with self._operations.start_span(
            "lre.routing.plan",
            {"routing.strategy": request.routing_strategy.value},
        ):
            plan = self._plan(self._router, request, execution)
        candidates = plan.candidates
        remaining_fallbacks = self._max_fallbacks
        attempts: list[RoutingAttempt] = []
        last_error: ProviderError | None = None

        logger.info(
            "routing.selected strategy=%s provider=%s model=%s reason=%s",
            plan.strategy.value,
            candidates[0].provider,
            candidates[0].model,
            plan.reason_for(candidates[0]),
        )

        for profile in candidates:
            if attempts and remaining_fallbacks == 0:
                break
            provider = self._providers[profile.provider]
            routed_request = request.model_copy(
                update={"provider": profile.provider, "model": profile.model}
            )
            try:
                with self._circuits.attempt(provider.name):
                    execution.require_cost_tracking(profile)
                    routed_request, reservation = self._reserve(
                        execution, routed_request, profile, plan
                    )
                    if attempts:
                        remaining_fallbacks -= 1
                        self._operations.emit("fallback.count")
                    response = await self._call_provider(
                        provider,
                        routed_request,
                        model_name=profile.model,
                    )
                    if not profile.matches_response(response.provider, response.model):
                        raise ProviderResponseError("Response identity differs from routed profile")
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

            self._operations.usage(response.usage, profile)
            execution.record_usage(response.usage, profile, reservation)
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
                reason=plan.reason_for(profile),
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

    async def _generate_stream_with_routing(
        self,
        request: GenerateRequest,
        execution: GuardrailExecution,
    ) -> AsyncGenerator[GenerateStreamEvent]:
        if self._router is None:
            raise ModelRoutingError("Model router is not configured")
        with self._operations.start_span(
            "lre.routing.plan",
            {"routing.strategy": request.routing_strategy.value},
        ):
            plan = self._plan(self._router, request, execution)
        candidates = plan.candidates
        remaining_fallbacks = self._max_fallbacks
        attempts: list[RoutingAttempt] = []
        last_error: ProviderError | None = None

        for profile in candidates:
            if attempts and remaining_fallbacks == 0:
                break
            provider = self._providers[profile.provider]
            routed_request = request.model_copy(
                update={"provider": profile.provider, "model": profile.model}
            )
            received_content = False
            try:
                with self._circuits.attempt(provider.name):
                    execution.require_cost_tracking(profile)
                    routed_request, reservation = self._reserve(
                        execution, routed_request, profile, plan
                    )
                    if attempts:
                        remaining_fallbacks -= 1
                        self._operations.emit("fallback.count")
                    events = self._call_provider_stream(
                        provider,
                        routed_request,
                        model_name=profile.model,
                    )
                    async with aclosing(events):
                        async for event in events:
                            if not profile.matches_response(event.provider, event.model):
                                raise ProviderResponseError(
                                    "Stream identity differs from routed profile"
                                )
                            if event.event_type == "chunk":
                                received_content = True
                                yield event
                                continue
                            if event.usage is None:
                                raise ProviderResponseError(
                                    "Provider stream completed without usage metadata"
                                )
                            self._operations.usage(event.usage, profile)
                            execution.record_usage(event.usage, profile, reservation)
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
                                reason=plan.reason_for(profile),
                                attempts=attempts,
                            )
                            break
                        else:
                            raise ProviderResponseError(
                                "Provider stream ended without a completion event"
                            )
                yield event.model_copy(update={"routing_decision": decision})
                return
            except (
                ProviderUnavailableError,
                ProviderTimeoutError,
                ProviderRateLimitError,
            ) as exc:
                if received_content:
                    raise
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
                    "routing.stream_attempt_failed provider=%s model=%s failure_type=%s",
                    profile.provider,
                    profile.model,
                    type(exc).__name__,
                )

        if last_error is None:
            raise ModelRoutingError("Routing produced no provider stream attempts")
        if len(attempts) == 1:
            raise last_error
        raise ProviderFallbackError(
            f"All {len(attempts)} configured provider stream attempts failed"
        ) from last_error

    async def _call_provider(
        self,
        provider: ProviderAdapter,
        request: GenerateRequest,
        *,
        model_name: str | None = None,
    ) -> GenerateResponse:
        attributes: dict[str, str] = {"provider.name": provider.name}
        if model_name is not None:
            attributes["model.name"] = model_name
        if self._include_content_in_traces:
            attributes["prompt.content"] = json.dumps(
                [message.model_dump(mode="json") for message in request.messages],
                separators=(",", ":"),
            )
        with (
            self._operations.attempt(provider.name),
            self._operations.start_span("lre.provider.generate", attributes) as span,
        ):
            try:
                response = await provider.generate(request)
            except Exception as exc:
                span.set_error(type(exc).__name__)
                raise
            if self._include_content_in_traces:
                span.set_attribute("response.content", response.content)
            return response

    async def _call_provider_stream(
        self,
        provider: ProviderAdapter,
        request: GenerateRequest,
        *,
        model_name: str | None = None,
    ) -> AsyncGenerator[GenerateStreamEvent]:
        attributes: dict[str, str] = {"provider.name": provider.name}
        if model_name is not None:
            attributes["model.name"] = model_name
        if self._include_content_in_traces:
            attributes["prompt.content"] = json.dumps(
                [message.model_dump(mode="json") for message in request.messages],
                separators=(",", ":"),
            )
        response_parts: list[str] | None = [] if self._include_content_in_traces else None
        with (
            self._operations.attempt(provider.name),
            self._operations.start_span(
                "lre.provider.generate_stream",
                attributes,
            ) as span,
        ):
            try:
                terminal: GenerateStreamEvent | None = None
                events = provider.generate_stream(request)
                async with aclosing(events):
                    async for event in events:
                        if event.event_type == "completed":
                            terminal = event
                            break
                        if response_parts is not None and event.content is not None:
                            response_parts.append(event.content)
                        yield event
                if response_parts is not None:
                    span.set_attribute("response.content", "".join(response_parts))
            except Exception as exc:
                span.set_error(type(exc).__name__)
                raise

        if terminal is not None:
            yield terminal

    async def aclose(self) -> None:
        errors: list[Exception] = []
        if self._context_manager is not None:
            try:
                await self._context_manager.aclose()
            except Exception as exc:
                errors.append(exc)
        closed: set[int] = set()
        for provider in self._providers.values():
            provider_id = id(provider)
            if provider_id not in closed:
                closed.add(provider_id)
                try:
                    await provider.aclose()
                except Exception as exc:
                    errors.append(exc)
        if errors:
            raise ExceptionGroup("Provider shutdown failed", errors)
