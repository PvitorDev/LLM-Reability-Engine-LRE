from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, suppress
from threading import Lock
from time import perf_counter
from types import TracebackType
from typing import Protocol, cast

from lre.observability.tracing import Span, TraceAttribute

_TRACE_ATTRIBUTES = frozenset(
    {
        "lre.operation",
        "provider.name",
        "model.name",
        "routing.strategy",
        "error.type",
    }
)
_CONTENT_ATTRIBUTES = frozenset({"prompt.content", "response.content"})
_METRIC_VALUES = {
    "direction": {"input", "output"},
    "operation": {"generate", "generate_stream"},
    "reason": {"queue_full", "queue_timeout", "global", "tenant"},
    "state": {"open", "closed", "half_open"},
}
_SPAN_NAMES = frozenset(
    {
        "lre.generate",
        "lre.generate_stream",
        "lre.provider.generate",
        "lre.provider.generate_stream",
        "lre.routing.plan",
    }
)


class _OtelSpan(Protocol):
    def set_attribute(self, key: str, value: TraceAttribute) -> None: ...

    def set_status(self, status: object) -> None: ...


class _OtelTracer(Protocol):
    def start_as_current_span(
        self,
        name: str,
        *,
        attributes: Mapping[str, TraceAttribute] | None = None,
        record_exception: bool = True,
        set_status_on_exception: bool = True,
    ) -> AbstractContextManager[_OtelSpan]: ...


class _Histogram(Protocol):
    def record(
        self,
        amount: float,
        attributes: Mapping[str, TraceAttribute] | None = None,
    ) -> None: ...


class _Counter(Protocol):
    def add(
        self,
        amount: float,
        attributes: Mapping[str, TraceAttribute] | None = None,
    ) -> None: ...


class _Gauge(Protocol):
    def set(
        self, amount: float, attributes: Mapping[str, TraceAttribute] | None = None
    ) -> None: ...


class _Meter(Protocol):
    def create_gauge(self, name: str) -> _Gauge: ...

    def create_histogram(
        self,
        name: str,
        unit: str = "",
        description: str = "",
    ) -> _Histogram: ...

    def create_up_down_counter(self, name: str) -> _Counter: ...

    def create_counter(
        self,
        name: str,
        unit: str = "",
        description: str = "",
    ) -> _Counter: ...


class _TracerProvider(Protocol):
    def get_tracer(self, name: str) -> _OtelTracer: ...


class _MeterProvider(Protocol):
    def get_meter(self, name: str) -> _Meter: ...


class _StatusCodes(Protocol):
    ERROR: object


class _TraceApi(Protocol):
    get_tracer: Callable[[str], _OtelTracer]
    Status: Callable[..., object]
    StatusCode: _StatusCodes


class _MetricsApi(Protocol):
    get_meter: Callable[[str], _Meter]


class OpenTelemetryTracer:
    def __init__(
        self,
        *,
        tracer_name: str = "lre",
        meter_name: str = "lre",
        include_content: bool = False,
        tracer_provider: object | None = None,
        meter_provider: object | None = None,
    ) -> None:
        try:
            trace_api = cast(
                _TraceApi,
                importlib.import_module("opentelemetry.trace"),
            )
            metrics_api = cast(
                _MetricsApi,
                importlib.import_module("opentelemetry.metrics"),
            )
            importlib.import_module("opentelemetry.sdk")
        except ModuleNotFoundError as exc:
            missing_module = exc.name or "opentelemetry"
            if missing_module.startswith("opentelemetry"):
                raise ImportError(
                    "OpenTelemetry support requires the optional extra; "
                    "install with `pip install llm-reliability-engine[observability]`"
                ) from exc
            raise

        get_tracer = trace_api.get_tracer
        get_meter = metrics_api.get_meter
        if tracer_provider is not None:
            get_tracer = cast(_TracerProvider, tracer_provider).get_tracer
        if meter_provider is not None:
            get_meter = cast(_MeterProvider, meter_provider).get_meter

        self._tracer = get_tracer(tracer_name)
        meter = get_meter(meter_name)
        self._duration = meter.create_histogram(
            "lre.span.duration",
            unit="s",
            description="Duration of LRE execution spans",
        )
        self._errors = meter.create_counter(
            "lre.span.errors",
            unit="{error}",
            description="Number of failed LRE execution spans",
        )
        self._providers: set[str] = set()
        self._provider_lock = Lock()
        self._sessions = meter.create_gauge("lre.sessions.active")
        self._histograms = {
            name: meter.create_histogram("lre." + name, unit="s")
            for name in ("provider.latency", "queue.wait.duration")
        }
        self._counters = {
            name: meter.create_counter("lre." + name)
            for name in (
                "requests.rejected",
                "provider.failures",
                "fallback.count",
                "tokens.consumed",
                "cost.estimated",
                "guardrails.blocked",
                "sessions.expired",
                "sessions.discarded",
                "sessions.rejected",
                "circuit_breaker.transitions",
            )
        }
        self._counters.update(
            {
                name: meter.create_up_down_counter("lre." + name)
                for name in ("requests.active", "queue.depth")
            }
        )
        self._status_factory = trace_api.Status
        self._error_status = trace_api.StatusCode.ERROR
        self._include_content = include_content

    def record_metric(self, name: str, value: float, attributes: Mapping[str, str]) -> None:
        key = name.removeprefix("lre.")
        labels = {
            k: v for k, v in attributes.items() if k in _METRIC_VALUES and v in _METRIC_VALUES[k]
        }
        provider = attributes.get("provider")
        if provider is not None:
            with self._provider_lock:
                if len(self._providers) < 32 and len(provider) <= 64:
                    self._providers.add(provider)
                labels["provider"] = provider if provider in self._providers else "other"
        if key == "sessions.active":
            self._sessions.set(value)
        elif key in self._histograms:
            self._histograms[key].record(value, labels)
        elif key in self._counters:
            self._counters[key].add(value, labels)

    def start_span(
        self,
        name: str,
        attributes: Mapping[str, TraceAttribute] | None = None,
    ) -> AbstractContextManager[Span]:
        safe_attributes = self._filter_attributes(attributes or {})
        span_context = self._tracer.start_as_current_span(
            name,
            attributes=safe_attributes,
            record_exception=False,
            set_status_on_exception=False,
        )
        return _OpenTelemetrySpanContext(
            name=name,
            span_context=span_context,
            duration=self._duration,
            errors=self._errors,
            status_factory=self._status_factory,
            error_status=self._error_status,
            attributes=safe_attributes,
            include_content=self._include_content,
        )

    def _filter_attributes(
        self,
        attributes: Mapping[str, TraceAttribute],
    ) -> dict[str, TraceAttribute]:
        allowed = _TRACE_ATTRIBUTES
        if self._include_content:
            allowed = allowed | _CONTENT_ATTRIBUTES
        return {key: value for key, value in attributes.items() if key in allowed}


class _OpenTelemetrySpanContext(AbstractContextManager[Span]):
    def __init__(
        self,
        *,
        name: str,
        span_context: AbstractContextManager[_OtelSpan],
        duration: _Histogram,
        errors: _Counter,
        status_factory: Callable[..., object],
        error_status: object,
        attributes: Mapping[str, TraceAttribute],
        include_content: bool,
    ) -> None:
        self._name = name
        self._span_context = span_context
        self._duration = duration
        self._errors = errors
        self._status_factory = status_factory
        self._error_status = error_status
        self._attributes = dict(attributes)
        self._include_content = include_content
        self._span: _OtelSpan | None = None
        self._started_at = 0.0
        self._error_recorded = False

    def __enter__(self) -> Span:
        self._started_at = perf_counter()
        self._span = self._span_context.__enter__()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool | None:
        if exc_type is not None:
            with suppress(Exception):
                self.set_error(exc_type.__name__)
        try:
            return self._span_context.__exit__(exc_type, exc_value, traceback)
        finally:
            self._duration.record(
                perf_counter() - self._started_at,
                attributes=self._safe_metric_attributes(),
            )

    def set_attribute(self, name: str, value: TraceAttribute) -> None:
        if name not in _TRACE_ATTRIBUTES and name not in _CONTENT_ATTRIBUTES:
            return
        if name in _CONTENT_ATTRIBUTES and not self._include_content:
            return
        self._attributes[name] = value
        if self._span is not None:
            self._span.set_attribute(name, value)

    def set_error(self, error_type: str) -> None:
        self.set_attribute("error.type", error_type)
        if self._span is not None:
            self._span.set_status(self._status_factory(self._error_status))
        if not self._error_recorded:
            self._errors.add(1, attributes=self._safe_metric_attributes())
            self._error_recorded = True

    def _safe_metric_attributes(self) -> dict[str, TraceAttribute]:
        return {"span.name": self._name if self._name in _SPAN_NAMES else "other"}
