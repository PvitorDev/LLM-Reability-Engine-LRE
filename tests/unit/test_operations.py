import asyncio
from collections.abc import AsyncGenerator

import pytest

from lre import ModelProfile, ModelRouter, ReliabilityEngine
from lre.core.exceptions import GuardrailViolationError, ProviderUnavailableError
from lre.core.models import (
    ExecutionStatus,
    GenerateRequest,
    GenerateResponse,
    GenerateStreamEvent,
    Message,
    MessageRole,
    Usage,
)
from lre.observability import NullTracer, OpenTelemetryTracer
from lre.providers.base import ProviderAdapter


class Stub(ProviderAdapter):
    def __init__(self, name: str = "primary") -> None:
        self._name = name
        self.error: Exception | None = None
        self.calls = 0
        self.gate: asyncio.Event | None = None
        self.started = asyncio.Event()
        self.partial = False

    @property
    def name(self) -> str:
        return self._name

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        self.calls += 1
        self.started.set()
        if self.gate:
            await self.gate.wait()
        if self.error:
            raise self.error
        return GenerateResponse(
            provider=self.name,
            model="m",
            content="secret reply",
            status=ExecutionStatus.COMPLETED,
            usage=Usage(input_tokens=3, output_tokens=2),
        )

    async def generate_stream(
        self, request: GenerateRequest
    ) -> AsyncGenerator[GenerateStreamEvent]:
        if self.partial:
            yield GenerateStreamEvent(
                event_type="chunk", provider=self.name, model="m", content="x"
            )
        response = await self.generate(request)
        yield GenerateStreamEvent(
            event_type="completed", provider=self.name, model="m", usage=response.usage
        )


def request(provider: str | None = "primary") -> GenerateRequest:
    return GenerateRequest(
        provider=provider, messages=[Message(role=MessageRole.USER, content="secret prompt")]
    )


def router() -> ModelRouter:
    return ModelRouter(
        [
            ModelProfile(
                provider=p,
                model="m",
                pricing_version="v",
                expected_latency_ms=1,
                input_cost_per_million=n,
                output_cost_per_million=n,
            )
            for n, p in enumerate(["primary", "backup"], 1)
        ]
    )


async def test_operational_metrics_and_privacy() -> None:
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader

    reader = InMemoryMetricReader()
    tracer = OpenTelemetryTracer(meter_provider=MeterProvider(metric_readers=[reader]))
    first, second = Stub(), Stub("backup")
    first.error = ProviderUnavailableError("hidden details")
    engine = ReliabilityEngine({"primary": first, "backup": second}, router=router(), tracer=tracer)
    await engine.generate(request(None))
    assert [ev.event_type async for ev in engine.generate_stream(request(None))] == ["completed"]
    with pytest.raises(GuardrailViolationError):
        await engine.generate(request().model_copy(update={"max_tokens": 999999}))
    metrics = {
        metric.name: metric.data.data_points
        for resource in reader.get_metrics_data().resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
    }
    assert sum(p.value for p in metrics["lre.requests.active"]) == 0
    assert sum(p.count for p in metrics["lre.provider.latency"]) == 4
    assert sum(p.value for p in metrics["lre.provider.failures"]) == 2
    assert sum(p.value for p in metrics["lre.fallback.count"]) == 2
    assert sum(p.value for p in metrics["lre.tokens.consumed"]) == 10
    assert sum(p.value for p in metrics["lre.cost.estimated"]) == pytest.approx(0.00002)
    assert sum(p.value for p in metrics["lre.guardrails.blocked"]) == 1
    assert "secret" not in repr(metrics) and "hidden" not in repr(metrics)


async def test_telemetry_failure_isolated() -> None:
    class Broken(NullTracer):
        def start_span(self, *args, **kwargs):
            raise RuntimeError("tracer offline")

        def record_metric(self, *args, **kwargs):
            raise RuntimeError("metrics offline")

    engine = ReliabilityEngine({"primary": Stub()}, tracer=Broken())
    assert (await engine.generate(request())).content == "secret reply"
    assert [ev.event_type async for ev in engine.generate_stream(request())] == ["completed"]


@pytest.mark.parametrize("persistent", [False, True])
def test_session_limits_idle_and_metrics(tmp_path, persistent: bool) -> None:
    from lre import (
        ContextManager,
        ContextSessionNotFoundError,
        SessionLimitError,
        SessionPolicy,
        SQLiteContextStore,
    )

    now = [100.0]
    events = []

    class Recorder(NullTracer):
        def record_metric(self, name, value, attributes):
            events.append((name, value, attributes))

    policy = SessionPolicy(max_sessions=2, max_sessions_per_tenant=1, idle_timeout_seconds=10)

    def manager():
        store = SQLiteContextStore(tmp_path / "idle.db") if persistent else None
        return ContextManager(
            len, store=store, session_policy=policy, clock=lambda: now[0], tracer=Recorder()
        )

    m = manager()
    m.create_session("private-tenant", "one")
    other = manager() if persistent else m
    with pytest.raises(SessionLimitError):
        other.create_session("private-tenant", "two")
    other.create_session("b", "one")
    with pytest.raises(SessionLimitError):
        m.create_session("c", "one")
    now[0] += 6
    assert m.get_messages("private-tenant", "one") == ()
    now[0] += 5
    assert other.cleanup_sessions() == 1
    with pytest.raises(ContextSessionNotFoundError):
        other.get_messages("b", "one")
    other.create_session("c", "one")
    assert m.get_messages("private-tenant", "one") == ()
    now[0] += 11
    with pytest.raises(ContextSessionNotFoundError):
        m.get_messages("private-tenant", "one")
    m.create_session("c", "one")
    assert any(n == "lre.sessions.active" for n, _, _ in events)
    assert sum(v for n, v, _ in events if n == "lre.sessions.expired") == 3
    assert "private-tenant" not in repr(events)


@pytest.mark.parametrize("persistent", [False, True])
async def test_active_turn_survives_cleanup_and_releases(tmp_path, persistent: bool) -> None:
    from lre import ContextManager, SessionPolicy, SQLiteContextStore

    now = [100.0]

    def manager():
        store = SQLiteContextStore(tmp_path / "lease.db") if persistent else None
        return ContextManager(
            len,
            store=store,
            session_policy=SessionPolicy(idle_timeout_seconds=1),
            clock=lambda: now[0],
        )

    m = manager()
    m.create_session("t", "s")
    other = manager() if persistent else m
    provider = Stub()
    provider.gate = asyncio.Event()
    engine = ReliabilityEngine({"primary": provider}, context_manager=m)
    task = asyncio.create_task(
        engine.generate(request(), tenant_id="t", session_id="s", context_max_tokens=10)
    )
    await asyncio.wait_for(provider.started.wait(), 2)
    now[0] += 2
    assert other.cleanup_sessions() == 0
    provider.gate.set()
    await task
    assert len(other.get_messages("t", "s")) == 2
    now[0] += 2
    assert other.cleanup_sessions() == 1
    await engine.aclose()


async def test_periodic_session_cleanup_stops() -> None:
    from lre import ContextManager, SessionPolicy

    now = [10.0]
    manager = ContextManager(
        len,
        session_policy=SessionPolicy(idle_timeout_seconds=1, cleanup_interval_seconds=0.01),
        clock=lambda: now[0],
    )
    manager.create_session("t", "s")
    manager.start_cleanup()
    manager.start_cleanup()
    now[0] += 2
    async with asyncio.timeout(2):
        while manager.session_count:
            await asyncio.sleep(0.01)
    await manager.aclose()
    manager.create_session("t", "s")
    now[0] += 2
    await asyncio.sleep(0.04)
    assert manager.session_count == 1
    await manager.aclose()


async def test_cancelled_turn_releases_sqlite_lease(tmp_path) -> None:
    from lre import ContextManager, SessionPolicy, SQLiteContextStore

    now = [20.0]
    m = ContextManager(
        len,
        store=SQLiteContextStore(tmp_path / "cancel.db"),
        session_policy=SessionPolicy(idle_timeout_seconds=1),
        clock=lambda: now[0],
    )
    m.create_session("t", "s")
    provider = Stub()
    provider.gate = asyncio.Event()
    engine = ReliabilityEngine({"primary": provider}, context_manager=m)
    task = asyncio.create_task(
        engine.generate(request(), tenant_id="t", session_id="s", context_max_tokens=10)
    )
    await asyncio.wait_for(provider.started.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    now[0] += 2
    assert m.cleanup_sessions() == 1


def test_sqlite_capacity_atomic_across_managers(tmp_path) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from lre import ContextManager, SessionLimitError, SessionPolicy, SQLiteContextStore

    path = tmp_path / "capacity.db"
    managers = [
        ContextManager(
            len, store=SQLiteContextStore(path), session_policy=SessionPolicy(max_sessions=1)
        )
        for _ in range(2)
    ]
    barrier = Barrier(2)

    def create(index: int) -> bool:
        barrier.wait(timeout=3)
        try:
            managers[index].create_session("tenant", str(index))
            return True
        except SessionLimitError:
            return False

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sum(pool.map(create, range(2))) == 1
    assert managers[0].session_count == 1


def test_session_gauge_after_reopening_store(tmp_path) -> None:
    from lre import ContextManager, SessionPolicy, SQLiteContextStore

    events = []

    class Recorder(NullTracer):
        def record_metric(self, name, value, attributes):
            events.append((name, value))

    store = SQLiteContextStore(tmp_path / "gauge.db")
    ContextManager(len, store=store).create_session("t", "s")
    manager = ContextManager(
        len, store=store, session_policy=SessionPolicy(max_sessions=3), tracer=Recorder()
    )
    manager.delete_session("t", "s")
    assert [v for n, v in events if n == "lre.sessions.active"] == [1, 0]


@pytest.mark.parametrize("stream", [False, True])
async def test_breaker_recovery_and_transition_metrics(stream: bool) -> None:
    from lre import CircuitBreakerPolicy, CircuitOpenError
    from lre.core.exceptions import ProviderAuthenticationError, ProviderTimeoutError

    transitions = []

    class Recorder(NullTracer):
        def record_metric(self, name, value, attributes):
            if name == "lre.circuit_breaker.transitions":
                transitions.append(attributes["state"])

    now = [0.0]
    provider = Stub()
    engine = ReliabilityEngine(
        {"primary": provider},
        tracer=Recorder(),
        circuit_breaker=CircuitBreakerPolicy(failure_threshold=2, recovery_timeout_seconds=10),
        clock=lambda: now[0],
    )

    async def run() -> None:
        if stream:
            assert [event.event_type async for event in engine.generate_stream(request())] == [
                "completed"
            ]
        else:
            await engine.generate(request())

    provider.error = ProviderAuthenticationError("auth")
    for _ in range(3):
        with pytest.raises(ProviderAuthenticationError):
            await run()
    provider.error = ProviderTimeoutError("timeout")
    for _ in range(2):
        with pytest.raises(ProviderTimeoutError):
            await run()
    with pytest.raises(CircuitOpenError):
        await run()
    assert provider.calls == 5
    now[0] = 10
    with pytest.raises(ProviderTimeoutError):
        await run()
    now[0] = 20
    provider.error = None
    await run()
    await run()
    assert transitions == ["open", "half_open", "open", "half_open", "closed"]


async def test_breaker_bounds_probes_and_releases_cancellation() -> None:
    from lre import CircuitBreakerPolicy, CircuitOpenError

    now = [0.0]
    provider = Stub()
    engine = ReliabilityEngine(
        {"primary": provider},
        circuit_breaker=CircuitBreakerPolicy(
            failure_threshold=1, recovery_timeout_seconds=1, half_open_max_calls=1
        ),
        clock=lambda: now[0],
    )
    provider.error = ProviderUnavailableError("offline")
    with pytest.raises(ProviderUnavailableError):
        await engine.generate(request())
    now[0] = 2
    provider.error = None
    provider.started.clear()
    provider.gate = asyncio.Event()
    probe = asyncio.create_task(engine.generate(request()))
    await asyncio.wait_for(provider.started.wait(), 2)
    with pytest.raises(CircuitOpenError):
        await asyncio.wait_for(engine.generate(request()), 1)
    assert provider.calls == 2
    probe.cancel()
    with pytest.raises(asyncio.CancelledError):
        await probe
    provider.gate.set()
    await engine.generate(request())
    assert provider.calls == 3


@pytest.mark.parametrize("stream", [False, True])
async def test_breaker_fallback_isolated_and_no_replay(stream: bool) -> None:
    from lre import CircuitBreakerPolicy, ExecutionGuardrails, GuardrailPolicy

    first, backup = Stub(), Stub("backup")
    engine = ReliabilityEngine(
        {"primary": first, "backup": backup},
        router=router(),
        circuit_breaker=CircuitBreakerPolicy(failure_threshold=1),
    )
    first.error = ProviderUnavailableError("offline")
    if stream:
        first.partial = True
        events = engine.generate_stream(request(None))
        assert (await anext(events)).content == "x"
        with pytest.raises(ProviderUnavailableError):
            await anext(events)
        assert backup.calls == 0
    else:
        assert (await engine.generate(request(None))).provider == "backup"
    execution = ExecutionGuardrails(GuardrailPolicy(max_calls=1)).begin()
    if stream:
        assert [
            e.provider async for e in engine.generate_stream(request(None), execution=execution)
        ] == ["backup"]
    else:
        assert (await engine.generate(request(None), execution=execution)).provider == "backup"
    assert first.calls == 1


@pytest.mark.parametrize("stream", [True, False])
async def test_open_provider_models_do_not_hide_healthy_backup(stream: bool) -> None:
    from lre import CircuitBreakerPolicy

    first, second = Stub(), Stub("backup")
    first.error = ProviderUnavailableError("offline")
    profiles = [
        ModelProfile(
            provider=p,
            model=m,
            pricing_version="test",
            expected_latency_ms=1,
            input_cost_per_million=n,
            output_cost_per_million=n,
        )
        for n, (p, m) in enumerate([("primary", "m"), ("primary", "m2"), ("backup", "m")])
    ]
    engine = ReliabilityEngine(
        {"primary": first, "backup": second},
        router=ModelRouter(profiles),
        max_fallbacks=1,
        circuit_breaker=CircuitBreakerPolicy(failure_threshold=1),
    )
    if stream:
        assert [e.provider async for e in engine.generate_stream(request(None))] == ["backup"]
    else:
        assert (await engine.generate(request(None))).provider == "backup"
    assert first.calls == second.calls == 1


async def test_late_success_cannot_close_reopened_breaker() -> None:
    from lre import CircuitBreakerPolicy, CircuitOpenError

    gate = asyncio.Event()

    class Delayed(Stub):
        async def generate(self, req: GenerateRequest) -> GenerateResponse:
            if req.temperature is None:
                self.started.set()
                await gate.wait()
                return await super().generate(req)
            raise ProviderUnavailableError("offline")

    provider = Delayed()
    engine = ReliabilityEngine(
        {"primary": provider}, circuit_breaker=CircuitBreakerPolicy(failure_threshold=1)
    )
    earlier = asyncio.create_task(engine.generate(request()))
    await asyncio.wait_for(provider.started.wait(), 2)
    with pytest.raises(ProviderUnavailableError):
        await engine.generate(request().model_copy(update={"temperature": 0.5}))
    gate.set()
    await earlier
    with pytest.raises(CircuitOpenError):
        await engine.generate(request())


def test_operational_settings_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    from lre.config.settings import LRESettings

    monkeypatch.setenv("LRE_CIRCUIT_BREAKER", '{"failure_threshold":3}')
    monkeypatch.setenv("LRE_OTEL_ENABLED", "true")
    settings = LRESettings()
    assert settings.otel_enabled and settings.circuit_breaker.failure_threshold == 3
    monkeypatch.setenv("LRE_CIRCUIT_BREAKER", "null")
    assert LRESettings().circuit_breaker is None


def test_metric_dimensions_are_bounded() -> None:
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader

    reader = InMemoryMetricReader()
    tracer = OpenTelemetryTracer(meter_provider=MeterProvider(metric_readers=[reader]))
    for i in range(100):
        tracer.record_metric(
            "lre.provider.failures", 1, {"provider": f"p{i}", "reason": f"sensitive{i}"}
        )
        with tracer.start_span(f"sensitive{i}", {"model.name": f"sensitive{i}"}):
            pass
    metrics = {
        metric.name: metric.data.data_points
        for resource in reader.get_metrics_data().resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
    }
    assert len(metrics["lre.provider.failures"]) <= 33
    assert "sensitive" not in repr(metrics)
    assert sum(p.value for p in metrics["lre.provider.failures"]) == 100


def test_cleanup_drops_cached_sqlite_sessions_removed_by_another_manager(tmp_path) -> None:
    from lre import ContextManager, SessionPolicy, SQLiteContextStore

    now = [100.0]

    def make():
        return ContextManager(
            len,
            store=SQLiteContextStore(tmp_path / "cache.db"),
            session_policy=SessionPolicy(idle_timeout_seconds=1),
            clock=lambda: now[0],
        )

    owner, cleaner = make(), make()
    owner.create_session("t", "s")
    now[0] += 2
    assert cleaner.cleanup_sessions() == 1
    owner.cleanup_sessions()
    assert not owner._sessions
    assert not owner._critical_manifests
    assert not owner._revisions


async def test_telemetry_exit_never_swallows_or_replaces_failures() -> None:
    class Faulty(NullTracer):
        def start_span(self, *args, **kwargs):
            return self

        def __enter__(self):
            return self

        def __exit__(self, *args):
            raise ValueError("metrics error")

        def set_attribute(self, *args):
            raise ValueError("attribute error")

        def set_error(self, *args):
            raise ValueError("status error")

    provider = Stub()
    provider.error = ProviderUnavailableError("original failure")
    engine = ReliabilityEngine({"primary": provider}, tracer=Faulty())
    with pytest.raises(ProviderUnavailableError, match="original failure"):
        await engine.generate(request())


async def test_session_cleanup_auto_start_and_engine_shutdown() -> None:
    from lre import ContextManager, SessionPolicy

    manager = ContextManager(
        len, session_policy=SessionPolicy(idle_timeout_seconds=20, cleanup_interval_seconds=120)
    )
    manager.create_session("t", "s")
    engine = ReliabilityEngine({"primary": Stub()}, context_manager=manager)
    await engine.generate(request(), tenant_id="t", session_id="s", context_max_tokens=10)
    assert manager._lifecycle.task is not None
    await asyncio.wait_for(engine.aclose(), 1)
    assert manager._lifecycle.task is None
