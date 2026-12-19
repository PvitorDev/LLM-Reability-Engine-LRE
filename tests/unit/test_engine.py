import asyncio
from collections.abc import AsyncGenerator
from pathlib import Path

import pytest

from lre import ContextManager, SQLiteContextStore
from lre.core.engine import ReliabilityEngine
from lre.core.exceptions import (
    ContextBudgetExceededError,
    ExecutionTimeoutError,
    GuardrailViolationError,
    ProviderAuthenticationError,
    ProviderStreamingUnsupportedError,
    ProviderUnavailableError,
)
from lre.core.models import (
    ExecutionStatus,
    GenerateRequest,
    GenerateResponse,
    GenerateStreamEvent,
    Message,
    MessageRole,
    Usage,
)
from lre.guardrails import ExecutionGuardrails, GuardrailPolicy
from lre.providers.base import ProviderAdapter
from lre.routing import ModelProfile, ModelRouter


class RecordingSpan:
    def __init__(
        self,
        name: str,
        attributes: dict[str, str | int | float | bool],
    ) -> None:
        self.name = name
        self.attributes = attributes
        self.error_type: str | None = None

    def __enter__(self) -> "RecordingSpan":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: object,
    ) -> None:
        return None

    def set_attribute(self, name: str, value: str | int | float | bool) -> None:
        self.attributes[name] = value

    def set_error(self, error_type: str) -> None:
        self.error_type = error_type


class RecordingTracer:
    def __init__(self) -> None:
        self.spans: list[RecordingSpan] = []

    def start_span(
        self,
        name: str,
        attributes: dict[str, str | int | float | bool] | None = None,
    ) -> RecordingSpan:
        span = RecordingSpan(name, dict(attributes or {}))
        self.spans.append(span)
        return span


class FakeProvider(ProviderAdapter):
    def __init__(
        self,
        provider_name: str,
        error: Exception | None = None,
        *,
        usage: Usage | None = None,
        delay_seconds: float = 0,
    ) -> None:
        self._provider_name = provider_name
        self.error = error
        self.usage = usage or Usage()
        self.delay_seconds = delay_seconds
        self.calls = 0
        self.last_request: GenerateRequest | None = None

    @property
    def name(self) -> str:
        return self._provider_name

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        self.calls += 1
        self.last_request = request
        if self.delay_seconds:
            await asyncio.sleep(self.delay_seconds)
        if self.error is not None:
            raise self.error
        return GenerateResponse(
            content="Generated",
            provider=self.name,
            model=request.model or "test-model",
            status=ExecutionStatus.COMPLETED,
            usage=self.usage,
        )

    async def generate_stream(
        self,
        request: GenerateRequest,
    ) -> AsyncGenerator[GenerateStreamEvent]:
        self.calls += 1
        self.last_request = request
        if self.delay_seconds:
            await asyncio.sleep(self.delay_seconds)
        if self.error is not None:
            raise self.error
        yield GenerateStreamEvent(
            event_type="chunk",
            provider=self.name,
            model=request.model or "test-model",
            content="Generated",
        )
        yield GenerateStreamEvent(
            event_type="completed",
            provider=self.name,
            model=request.model or "test-model",
            usage=self.usage,
        )


class CancellableStreamProvider(FakeProvider):
    closed = False

    async def generate_stream(
        self,
        request: GenerateRequest,
    ) -> AsyncGenerator[GenerateStreamEvent]:
        try:
            yield GenerateStreamEvent(
                event_type="chunk",
                provider=self.name,
                model=request.model or "test-model",
                content="partial",
            )
            await asyncio.Event().wait()
        finally:
            self.closed = True


class PartialFailureStreamProvider(FakeProvider):
    async def generate_stream(
        self,
        request: GenerateRequest,
    ) -> AsyncGenerator[GenerateStreamEvent]:
        yield GenerateStreamEvent(
            event_type="chunk",
            provider=self.name,
            model=request.model or "test-model",
            content="partial",
        )
        raise ProviderUnavailableError("stream interrupted")


class GenerateOnlyProvider(ProviderAdapter):
    @property
    def name(self) -> str:
        return "legacy"

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        return GenerateResponse(
            content="Generated",
            provider=self.name,
            model=request.model or "test-model",
            status=ExecutionStatus.COMPLETED,
        )


def _profile(provider: str, model: str, cost: float) -> ModelProfile:
    return ModelProfile(
        provider=provider,
        model=model,
        pricing_version="test-v1",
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


@pytest.mark.asyncio
async def test_engine_caps_output_and_accounts_for_usage() -> None:
    provider = FakeProvider(
        "test",
        usage=Usage(input_tokens=4, output_tokens=3),
    )
    execution = ExecutionGuardrails(
        GuardrailPolicy(max_output_tokens=12, max_total_tokens=20)
    ).begin()
    engine = ReliabilityEngine({"test": provider})

    response = await engine.generate(
        GenerateRequest(
            provider="test",
            messages=[Message(role=MessageRole.USER, content="Hello")],
        ),
        execution=execution,
    )

    assert response.usage.output_tokens == 3
    assert provider.last_request is not None
    assert provider.last_request.max_tokens == 12
    assert execution.total_tokens == 7


@pytest.mark.asyncio
async def test_engine_stream_accounts_for_usage_after_completion() -> None:
    provider = FakeProvider("test", usage=Usage(input_tokens=4, output_tokens=3))
    execution = ExecutionGuardrails(
        GuardrailPolicy(max_output_tokens=12, max_total_tokens=20)
    ).begin()
    engine = ReliabilityEngine({"test": provider})

    events = [
        event
        async for event in engine.generate_stream(
            GenerateRequest(
                provider="test",
                messages=[Message(role=MessageRole.USER, content="Hello")],
            ),
            execution=execution,
        )
    ]

    assert [event.event_type for event in events] == ["chunk", "completed"]
    assert events[0].content == "Generated"
    assert execution.total_tokens == 7
    assert provider.last_request is not None
    assert provider.last_request.max_tokens == 12


@pytest.mark.asyncio
async def test_engine_stream_falls_back_before_returning_content() -> None:
    unavailable = FakeProvider("first", ProviderUnavailableError("offline"))
    available = FakeProvider("second", usage=Usage(input_tokens=2, output_tokens=1))
    engine = ReliabilityEngine(
        {"first": unavailable, "second": available},
        router=ModelRouter(
            [_profile("first", "cheap", 0), _profile("second", "backup", 1)]
        ),
    )

    events = [
        event
        async for event in engine.generate_stream(
            GenerateRequest(
                messages=[Message(role=MessageRole.USER, content="Hello")]
            )
        )
    ]

    assert [event.event_type for event in events] == ["chunk", "completed"]
    decision = events[-1].routing_decision
    assert decision is not None
    assert decision.selected_provider == "second"
    assert [attempt.outcome for attempt in decision.attempts] == [
        "failed",
        "succeeded",
    ]


@pytest.mark.asyncio
async def test_engine_stream_does_not_fallback_after_content_is_emitted() -> None:
    interrupted = PartialFailureStreamProvider("first")
    backup = FakeProvider("second")
    engine = ReliabilityEngine(
        {"first": interrupted, "second": backup},
        router=ModelRouter(
            [_profile("first", "cheap", 0), _profile("second", "backup", 1)]
        ),
    )
    events: list[GenerateStreamEvent] = []

    with pytest.raises(ProviderUnavailableError, match="stream interrupted"):
        async for event in engine.generate_stream(
            GenerateRequest(
                messages=[Message(role=MessageRole.USER, content="Hello")]
            )
        ):
            events.append(event)

    assert [event.content for event in events] == ["partial"]
    assert backup.calls == 0


@pytest.mark.asyncio
async def test_engine_stream_timeout_raises_guardrail_error() -> None:
    provider = FakeProvider("test", delay_seconds=0.1)
    engine = ReliabilityEngine(
        {"test": provider},
        guardrails=ExecutionGuardrails(GuardrailPolicy(timeout_seconds=0.01)),
    )

    with pytest.raises(ExecutionTimeoutError):
        _ = [
            event
            async for event in engine.generate_stream(
                GenerateRequest(
                    provider="test",
                    messages=[Message(role=MessageRole.USER, content="Hello")],
                )
            )
        ]


@pytest.mark.asyncio
async def test_engine_closes_provider_stream_when_consumer_stops_early() -> None:
    provider = CancellableStreamProvider("test")
    engine = ReliabilityEngine({"test": provider})
    stream = engine.generate_stream(
        GenerateRequest(
            provider="test",
            messages=[Message(role=MessageRole.USER, content="Hello")],
        )
    )

    first_event = await anext(stream)
    await stream.aclose()

    assert first_event.content == "partial"
    assert provider.closed


@pytest.mark.asyncio
async def test_engine_reports_unsupported_stream_for_legacy_provider() -> None:
    engine = ReliabilityEngine({"legacy": GenerateOnlyProvider()})

    with pytest.raises(ProviderStreamingUnsupportedError):
        _ = [
            event
            async for event in engine.generate_stream(
                GenerateRequest(
                    provider="legacy",
                    messages=[Message(role=MessageRole.USER, content="Hello")],
                )
            )
        ]


@pytest.mark.asyncio
async def test_engine_tracing_records_stages_without_prompt_or_response_content() -> None:
    tracer = RecordingTracer()
    engine = ReliabilityEngine({"test": FakeProvider("test")}, tracer=tracer)

    response = await engine.generate(
        GenerateRequest(
            provider="test",
            messages=[
                Message(
                    role=MessageRole.USER,
                    content="private prompt payload",
                )
            ],
        )
    )

    assert response.content == "Generated"
    assert [span.name for span in tracer.spans] == [
        "lre.generate",
        "lre.provider.generate",
    ]
    trace_data = repr(
        [(span.name, span.attributes, span.error_type) for span in tracer.spans]
    )
    assert "private prompt payload" not in trace_data
    assert "Generated" not in trace_data


@pytest.mark.asyncio
async def test_engine_tracing_records_error_type_without_exception_message() -> None:
    tracer = RecordingTracer()
    provider = FakeProvider(
        "test",
        ProviderUnavailableError("private response and secret-key=hidden"),
    )
    engine = ReliabilityEngine({"test": provider}, tracer=tracer)

    with pytest.raises(ProviderUnavailableError):
        await engine.generate(
            GenerateRequest(
                provider="test",
                messages=[Message(role=MessageRole.USER, content="private prompt")],
            )
        )

    assert [span.error_type for span in tracer.spans] == [
        "ProviderUnavailableError",
        "ProviderUnavailableError",
    ]
    trace_data = repr(
        [(span.name, span.attributes, span.error_type) for span in tracer.spans]
    )
    assert "private prompt" not in trace_data
    assert "secret-key=hidden" not in trace_data


@pytest.mark.asyncio
async def test_engine_trace_content_requires_explicit_opt_in() -> None:
    tracer = RecordingTracer()
    engine = ReliabilityEngine(
        {"test": FakeProvider("test")},
        tracer=tracer,
        include_content_in_traces=True,
    )

    await engine.generate(
        GenerateRequest(
            provider="test",
            messages=[
                Message(
                    role=MessageRole.USER,
                    content="explicitly included prompt",
                )
            ],
        )
    )

    provider_span = tracer.spans[1]
    assert "explicitly included prompt" in provider_span.attributes["prompt.content"]
    assert provider_span.attributes["response.content"] == "Generated"


@pytest.mark.asyncio
async def test_engine_rejects_repeated_request_in_same_execution() -> None:
    provider = FakeProvider("test")
    engine = ReliabilityEngine({"test": provider})
    execution = ExecutionGuardrails().begin()
    request = GenerateRequest(
        provider="test",
        messages=[Message(role=MessageRole.USER, content="Hello")],
    )

    await engine.generate(request, execution=execution)
    with pytest.raises(GuardrailViolationError, match="Repeated"):
        await engine.generate(request, execution=execution)

    assert provider.calls == 1


@pytest.mark.asyncio
async def test_engine_times_out_and_interrupts_slow_provider() -> None:
    provider = FakeProvider("test", delay_seconds=0.1)
    execution = ExecutionGuardrails(GuardrailPolicy(timeout_seconds=0.01)).begin()
    engine = ReliabilityEngine(
        {"test": provider},
    )

    with pytest.raises(ExecutionTimeoutError):
        await engine.generate(
            GenerateRequest(
                provider="test",
                messages=[Message(role=MessageRole.USER, content="Hello")],
            ),
            execution=execution,
        )

    assert provider.calls == 1
    with pytest.raises(GuardrailViolationError, match="interrupted"):
        await engine.generate(
            GenerateRequest(
                provider="test",
                messages=[Message(role=MessageRole.USER, content="Try again")],
            ),
            execution=execution,
        )


@pytest.mark.asyncio
async def test_explicit_interrupt_cancels_an_active_provider_call() -> None:
    provider = FakeProvider("test", delay_seconds=1)
    execution = ExecutionGuardrails().begin()
    engine = ReliabilityEngine({"test": provider})
    request = GenerateRequest(
        provider="test",
        messages=[Message(role=MessageRole.USER, content="Hello")],
    )
    task = asyncio.create_task(engine.generate(request, execution=execution))

    while provider.calls == 0:
        await asyncio.sleep(0)
    execution.interrupt("cancelled by caller")

    with pytest.raises(asyncio.CancelledError):
        await task
    assert provider.calls == 1


@pytest.mark.asyncio
async def test_engine_enforces_cost_limit_using_routed_profile() -> None:
    provider = FakeProvider(
        "test",
        usage=Usage(input_tokens=10, output_tokens=10),
    )
    router = ModelRouter([_profile("test", "model", 1_000_000)])
    engine = ReliabilityEngine(
        {"test": provider},
        router=router,
        input_token_counter=lambda request: 10,
        guardrails=ExecutionGuardrails(GuardrailPolicy(max_cost_usd=1)),
    )

    with pytest.raises(GuardrailViolationError) as error:
        await engine.generate(
            GenerateRequest(
                messages=[Message(role=MessageRole.USER, content="Hello")],
            )
        )

    assert error.value.code == "max_cost_usd"
    assert provider.calls == 0


@pytest.mark.asyncio
async def test_engine_uses_session_context_and_stores_successful_responses() -> None:
    context_manager = ContextManager(
        lambda messages: sum(len(message.content) for message in messages)
    )
    context_manager.create_session("tenant", "chat")
    provider = FakeProvider("test")
    engine = ReliabilityEngine(
        {"test": provider},
        context_manager=context_manager,
    )

    await engine.generate(
        GenerateRequest(
            provider="test",
            messages=[Message(role=MessageRole.USER, content="first")],
        ),
        tenant_id="tenant",
        session_id="chat",
        context_max_tokens=100,
    )
    await engine.generate(
        GenerateRequest(
            provider="test",
            messages=[Message(role=MessageRole.USER, content="second")],
        ),
        tenant_id="tenant",
        session_id="chat",
        context_max_tokens=100,
    )

    assert provider.last_request is not None
    assert [message.content for message in provider.last_request.messages] == [
        "first",
        "Generated",
        "second",
    ]
    assert [
        message.content for message in context_manager.get_messages("tenant", "chat")
    ] == ["first", "Generated", "second", "Generated"]


@pytest.mark.asyncio
async def test_engine_does_not_call_provider_when_session_context_exceeds_budget() -> None:
    context_manager = ContextManager(
        lambda messages: sum(len(message.content) for message in messages)
    )
    context_manager.create_session("tenant", "chat")
    context_manager.append(
        "tenant",
        "chat",
        Message(role=MessageRole.SYSTEM, content="critical"),
    )
    provider = FakeProvider("test")
    engine = ReliabilityEngine(
        {"test": provider},
        context_manager=context_manager,
    )

    with pytest.raises(ContextBudgetExceededError):
        await engine.generate(
            GenerateRequest(
                provider="test",
                messages=[Message(role=MessageRole.USER, content="new")],
            ),
            tenant_id="tenant",
            session_id="chat",
            context_max_tokens=3,
        )

    assert provider.calls == 0
    assert [
        message.content for message in context_manager.get_messages("tenant", "chat")
    ] == ["critical"]


@pytest.mark.asyncio
async def test_engine_requires_complete_context_options() -> None:
    engine = ReliabilityEngine({"test": FakeProvider("test")})

    with pytest.raises(ValueError, match="provided together"):
        await engine.generate(
            GenerateRequest(
                provider="test",
                messages=[Message(role=MessageRole.USER, content="Hello")],
            ),
            tenant_id="tenant",
        )


@pytest.mark.asyncio
async def test_engine_can_use_explicitly_persistent_session_context(tmp_path: Path) -> None:
    def token_counter(messages: tuple[Message, ...]) -> int:
        return sum(len(message.content) for message in messages)

    store = SQLiteContextStore(tmp_path / "engine-context.sqlite3")
    context_manager = ContextManager(token_counter, store=store)
    context_manager.create_session("tenant", "chat")
    provider = FakeProvider("test")
    engine = ReliabilityEngine(
        {"test": provider},
        context_manager=context_manager,
    )

    await engine.generate(
        GenerateRequest(
            provider="test",
            messages=[Message(role=MessageRole.USER, content="persist me")],
        ),
        tenant_id="tenant",
        session_id="chat",
        context_max_tokens=100,
    )

    restarted_manager = ContextManager(
        token_counter,
        store=SQLiteContextStore(tmp_path / "engine-context.sqlite3"),
    )
    assert [
        message.content
        for message in restarted_manager.get_messages("tenant", "chat")
    ] == ["persist me", "Generated"]


async def test_current_turn_must_fit_before_generation() -> None:
    manager = ContextManager(lambda ms: sum(len(m.content) for m in ms))
    manager.create_session("t", "s")
    provider = FakeProvider("test")
    engine = ReliabilityEngine({"test": provider}, context_manager=manager)
    with pytest.raises(ContextBudgetExceededError):
        await engine.generate(
            GenerateRequest(
                provider="test", messages=[Message(role=MessageRole.USER, content="abc")]
            ),
            tenant_id="t",
            session_id="s",
            context_max_tokens=2,
        )
    assert provider.calls == 0
    assert not manager.get_messages("t", "s")


@pytest.mark.parametrize("stream", [False, True])
async def test_wrong_identity_rejected_before_pricing(stream: bool) -> None:
    from lre.core.exceptions import ProviderResponseError

    provider = FakeProvider("other", usage=Usage(input_tokens=1, output_tokens=1))
    engine = ReliabilityEngine({"test": provider}, router=ModelRouter([_profile("test", "m", 1)]))
    request = GenerateRequest(messages=[Message(role=MessageRole.USER, content="x")])
    with pytest.raises(ProviderResponseError):
        if stream:
            async for _ in engine.generate_stream(request):
                pytest.fail("Unverified chunk")
        else:
            await engine.generate(request)


@pytest.mark.parametrize("stream", [False, True])
async def test_budget_before_provider(stream: bool) -> None:
    provider = FakeProvider("test")
    engine = ReliabilityEngine(
        {"test": provider},
        router=ModelRouter([_profile("test", "m", 1_000_000)]),
        input_token_counter=lambda request: 3,
        guardrails=ExecutionGuardrails(GuardrailPolicy(max_cost_usd=2)),
    )
    request = GenerateRequest(messages=[Message(role=MessageRole.USER, content="x")])
    with pytest.raises(GuardrailViolationError, match="cost"):
        if stream:
            async for _ in engine.generate_stream(request):
                pytest.fail("Budget exceeded")
        else:
            await engine.generate(request)
    assert provider.calls == 0


async def test_reserve_input_and_reconcile_usage() -> None:
    provider = FakeProvider("test", usage=Usage(input_tokens=3, output_tokens=1))
    engine = ReliabilityEngine({"test": provider}, input_token_counter=lambda request: 3)
    execution = ExecutionGuardrails(GuardrailPolicy(max_total_tokens=6)).begin()
    await engine.generate(
        GenerateRequest(provider="test", messages=[Message(role=MessageRole.USER, content="a")]),
        execution=execution,
    )
    assert provider.last_request and provider.last_request.max_tokens == 3
    assert execution.total_tokens == 4
    with pytest.raises(GuardrailViolationError):
        await engine.generate(
            GenerateRequest(
                provider="test", messages=[Message(role=MessageRole.USER, content="b")]
            ),
            execution=execution,
        )
    assert provider.calls == 1


async def test_session_wait_counts_towards_timeout() -> None:
    manager = ContextManager(len)
    manager.create_session("t", "s")
    engine = ReliabilityEngine(
        {"test": FakeProvider("test")},
        context_manager=manager,
        guardrails=ExecutionGuardrails(GuardrailPolicy(timeout_seconds=0.02)),
    )
    lock = asyncio.Lock()
    engine._context_locks["t", "s"] = lock
    await lock.acquire()
    asyncio.get_running_loop().call_later(0.15, lock.release)
    with pytest.raises(ExecutionTimeoutError):
        await engine.generate(
            GenerateRequest(
                provider="test", messages=[Message(role=MessageRole.USER, content="x")]
            ),
            tenant_id="t",
            session_id="s",
            context_max_tokens=10,
        )


async def test_routed_stream_success_span() -> None:
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from lre.observability import OpenTelemetryTracer

    exporter = InMemorySpanExporter()
    tracing = TracerProvider()
    tracing.add_span_processor(SimpleSpanProcessor(exporter))
    engine = ReliabilityEngine(
        {"test": FakeProvider("test")},
        router=ModelRouter([_profile("test", "m", 1)]),
        tracer=OpenTelemetryTracer(tracer_provider=tracing),
    )
    request = GenerateRequest(messages=[Message(role=MessageRole.USER, content="x")])
    assert [ev.event_type async for ev in engine.generate_stream(request)] == ["chunk", "completed"]
    spans = [s for s in exporter.get_finished_spans() if s.name == "lre.provider.generate_stream"]
    assert len(spans) == 1 and "error.type" not in spans[0].attributes


@pytest.mark.parametrize("stream", [False, True])
async def test_model_alias_requires_explicit_pricing_equivalence(stream: bool) -> None:
    from lre.core.exceptions import ProviderResponseError

    class VersionedProvider(FakeProvider):
        async def generate(self, request: GenerateRequest) -> GenerateResponse:
            return await super().generate(request.model_copy(update={"model": "v1"}))

        async def generate_stream(
            self, request: GenerateRequest
        ) -> AsyncGenerator[GenerateStreamEvent]:
            async for event in super().generate_stream(request.model_copy(update={"model": "v1"})):
                yield event

    profile = _profile("test", "latest", 1)
    request = GenerateRequest(messages=[Message(role=MessageRole.USER, content="x")])
    provider = VersionedProvider("test", usage=Usage(input_tokens=1, output_tokens=1))

    async def run(p: ModelProfile) -> None:
        engine = ReliabilityEngine({"test": provider}, router=ModelRouter([p]))
        if stream:
            assert [ev.event_type async for ev in engine.generate_stream(request)] == [
                "chunk",
                "completed",
            ]
        else:
            assert (await engine.generate(request)).model == "v1"

    with pytest.raises(ProviderResponseError):
        await run(profile)
    await run(
        ModelProfile(**profile.model_dump(exclude={"response_aliases"}), response_aliases={"v1"})
    )


async def test_cost_reservation_caps_output_and_rejects_missing_usage() -> None:
    provider = FakeProvider("test")
    engine = ReliabilityEngine(
        {"test": provider},
        router=ModelRouter([_profile("test", "m", 1_000_000)]),
        input_token_counter=lambda request: 2,
        guardrails=ExecutionGuardrails(GuardrailPolicy(max_cost_usd=5)),
    )
    with pytest.raises(GuardrailViolationError) as exc:
        await engine.generate(
            GenerateRequest(messages=[Message(role=MessageRole.USER, content="x")])
        )
    assert exc.value.code == "usage_unavailable"
    assert provider.last_request and provider.last_request.max_tokens == 3


async def test_cost_reconciliation_still_blocks_overreported_usage() -> None:
    provider = FakeProvider("test", usage=Usage(input_tokens=5, output_tokens=1))
    engine = ReliabilityEngine(
        {"test": provider},
        router=ModelRouter([_profile("test", "m", 1_000_000)]),
        input_token_counter=lambda request: 1,
        guardrails=ExecutionGuardrails(GuardrailPolicy(max_cost_usd=5)),
    )
    with pytest.raises(GuardrailViolationError) as exc:
        await engine.generate(
            GenerateRequest(messages=[Message(role=MessageRole.USER, content="x")])
        )
    assert exc.value.code == "max_cost_usd"
    assert provider.calls == 1


@pytest.mark.parametrize("cancel", [False, True])
async def test_turn_failure_preserves_history(cancel: bool) -> None:
    manager = ContextManager(len)
    manager.create_session("t", "s")
    original = Message(role=MessageRole.USER, content="history")
    manager.append("t", "s", original)
    provider = FakeProvider(
        "test", error=ProviderUnavailableError("offline"), delay_seconds=1 if cancel else 0
    )
    engine = ReliabilityEngine({"test": provider}, context_manager=manager)
    task = asyncio.create_task(
        engine.generate(
            GenerateRequest(
                provider="test", messages=[Message(role=MessageRole.USER, content="question")]
            ),
            tenant_id="t",
            session_id="s",
            context_max_tokens=1,
        )
    )
    if cancel:
        await asyncio.sleep(0)
        task.cancel()
    with pytest.raises(asyncio.CancelledError if cancel else ProviderUnavailableError):
        await task
    assert manager.get_messages("t", "s") == (original,)


async def test_turn_detects_concurrent_writer(tmp_path: Path) -> None:
    from lre.core.exceptions import ContextPersistenceError

    path = tmp_path / "turn.db"
    manager = ContextManager(len, store=SQLiteContextStore(path))
    other = ContextManager(len, store=SQLiteContextStore(path))
    manager.create_session("t", "s")
    external = Message(role=MessageRole.USER, content="other")

    class Writer(FakeProvider):
        async def generate(self, request: GenerateRequest) -> GenerateResponse:
            assert other.get_messages("t", "s") == ()
            other.append("t", "s", external)
            return await super().generate(request)

    engine = ReliabilityEngine({"test": Writer("test")}, context_manager=manager)
    with pytest.raises(ContextPersistenceError, match="changed"):
        await engine.generate(
            GenerateRequest(
                provider="test", messages=[Message(role=MessageRole.USER, content="q")]
            ),
            tenant_id="t",
            session_id="s",
            context_max_tokens=2,
        )
    assert manager.get_messages("t", "s") == (external,)


async def test_shutdown_collects_errors_once_per_provider() -> None:
    closed: list[str] = []

    class Closing(FakeProvider):
        async def aclose(self) -> None:
            closed.append(self.name)
            if self.name != "healthy":
                raise RuntimeError(self.name)

    first = Closing("first")
    engine = ReliabilityEngine(
        {"first": first, "alias": first, "healthy": Closing("healthy"), "last": Closing("last")}
    )
    with pytest.raises(ExceptionGroup) as error:
        await engine.aclose()
    assert closed == ["first", "healthy", "last"]
    assert [str(exc) for exc in error.value.exceptions] == ["first", "last"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_estimated_routing_prices_each_candidate_once(stream: bool) -> None:
    from lre.core.models import RoutingStrategy

    counted = []

    def count(request: GenerateRequest) -> int:
        counted.append(request.model)
        return 10000

    providers = {
        name: FakeProvider(name, usage=Usage(input_tokens=10000, output_tokens=10))
        for name in ("a", "b")
    }
    router = ModelRouter(
        [
            _profile("a", "cheap-input", 0.1).model_copy(update={"output_cost_per_million": 2}),
            _profile("b", "balanced", 0.5),
        ]
    )
    engine = ReliabilityEngine(providers, router=router, input_token_counter=count)
    request = GenerateRequest(
        messages=[Message(role=MessageRole.USER, content="test")],
        max_tokens=100,
        routing_strategy=RoutingStrategy.ESTIMATED_COST,
    )
    if stream:
        response = [event async for event in engine.generate_stream(request)][-1]
    else:
        response = await engine.generate(request)
    assert response.provider == "a"
    assert counted == ["cheap-input", "balanced"]
    assert "0.0012" in response.routing_decision.reason
    assert "test-v1" in response.routing_decision.reason
    assert (await engine.generate(request.model_copy(update={"max_tokens": 5000}))).provider == "b"


@pytest.mark.asyncio
async def test_estimated_routing_skips_unaffordable_input() -> None:
    from lre.core.models import RoutingStrategy

    engine = ReliabilityEngine(
        {
            name: FakeProvider(name, usage=Usage(input_tokens=1, output_tokens=1))
            for name in ("a", "b")
        },
        router=ModelRouter([_profile("a", "a", 0), _profile("b", "b", 1)]),
        input_token_counter=lambda req: 100 if req.model == "a" else 1,
        guardrails=ExecutionGuardrails(GuardrailPolicy(max_total_tokens=100, max_cost_usd=0.001)),
    )
    result = await engine.generate(
        GenerateRequest(
            messages=[Message(role=MessageRole.USER, content="test")],
            max_tokens=10,
            routing_strategy=RoutingStrategy.ESTIMATED_COST,
        )
    )
    assert result.provider == "b"


@pytest.mark.asyncio
async def test_estimated_routing_prefers_full_output_over_truncation() -> None:
    from lre.core.models import RoutingStrategy

    engine = ReliabilityEngine(
        {name: FakeProvider(name) for name in ("a", "b")},
        router=ModelRouter([_profile("a", "a", 0), _profile("b", "b", 1)]),
        input_token_counter=lambda req: 99 if req.model == "a" else 1,
        guardrails=ExecutionGuardrails(GuardrailPolicy(max_total_tokens=100)),
    )
    result = await engine.generate(
        GenerateRequest(
            messages=[Message(role=MessageRole.USER, content="test")],
            max_tokens=10,
            routing_strategy=RoutingStrategy.ESTIMATED_COST,
        )
    )
    assert result.provider == "b"


@pytest.mark.asyncio
async def test_estimated_routing_bypasses_open_circuit_without_fallback() -> None:
    from lre.core.circuit import CircuitBreakerPolicy
    from lre.core.models import RoutingStrategy

    first = FakeProvider("a", error=ProviderUnavailableError("offline"))
    engine = ReliabilityEngine(
        {"a": first, "b": FakeProvider("b")},
        router=ModelRouter([_profile("a", "a", 0), _profile("b", "b", 1)]),
        circuit_breaker=CircuitBreakerPolicy(failure_threshold=1),
        max_fallbacks=0,
    )
    request = GenerateRequest(
        messages=[Message(role=MessageRole.USER, content="test")],
        routing_strategy=RoutingStrategy.ESTIMATED_COST,
    )
    with pytest.raises(ProviderUnavailableError):
        await engine.generate(request)
    assert (await engine.generate(request)).provider == "b"
    assert first.calls == 1
