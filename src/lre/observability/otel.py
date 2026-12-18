from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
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
_METRIC_ATTRIBUTES = frozenset(
    {"lre.operation", "provider.name", "model.name", "routing.strategy", "error.type"}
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
        amount: int,
        attributes: Mapping[str, TraceAttribute] | None = None,
    ) -> None: ...


class _Meter(Protocol):
    def create_histogram(
        self,
        name: str,
        unit: str = "",
        description: str = "",
    ) -> _Histogram: ...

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
        self._status_factory = trace_api.Status
        self._error_status = trace_api.StatusCode.ERROR
        self._include_content = include_content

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
        metric_attributes = {
            key: value
            for key, value in self._attributes.items()
            if key in _METRIC_ATTRIBUTES
        }
        metric_attributes["span.name"] = self._name
        return metric_attributes
