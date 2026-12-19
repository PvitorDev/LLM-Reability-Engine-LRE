from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from time import perf_counter

from lre.core.exceptions import GuardrailViolationError
from lre.core.models import Usage
from lre.cost import calculate_usage_cost
from lre.observability.tracing import NullTracer, Span, TraceAttribute, Tracer
from lre.routing.models import ModelProfile


class _SafeSpan:
    def __init__(self, span: Span) -> None:
        self.span = span

    def set_error(self, error_type: str) -> None:
        with suppress(Exception):
            self.span.set_error(error_type)

    def set_attribute(self, name: str, value: TraceAttribute) -> None:
        with suppress(Exception):
            self.span.set_attribute(name, value)


class Operations:
    def __init__(self, tracer: Tracer | None) -> None:
        self.tracer = tracer if tracer is not None else NullTracer()

    def emit(self, name: str, value: float = 1, **attributes: str) -> None:
        with suppress(Exception):
            record = getattr(self.tracer, "record_metric", None)
            if record is not None:
                record("lre." + name, value, attributes)

    @contextmanager
    def start_span(
        self, name: str, attributes: Mapping[str, TraceAttribute] | None = None
    ) -> Iterator[Span]:
        try:
            manager = self.tracer.start_span(name, attributes)
            span = manager.__enter__()
        except Exception:
            with NullTracer().start_span(name) as empty:
                yield empty
            return
        try:
            yield _SafeSpan(span)
        except BaseException as error:
            with suppress(Exception):
                manager.__exit__(type(error), error, error.__traceback__)
            raise
        else:
            with suppress(Exception):
                manager.__exit__(None, None, None)

    @contextmanager
    def request(self, operation: str) -> Iterator[None]:
        self.emit("requests.active", operation=operation)
        try:
            yield
        except GuardrailViolationError:
            self.emit("guardrails.blocked", operation=operation)
            raise
        finally:
            self.emit("requests.active", -1, operation=operation)

    @contextmanager
    def attempt(self, provider: str) -> Iterator[None]:
        started = perf_counter()
        try:
            yield
        except Exception:
            self.emit("provider.failures", provider=provider)
            raise
        finally:
            self.emit("provider.latency", perf_counter() - started, provider=provider)

    def usage(self, usage: Usage, profile: ModelProfile | None) -> None:
        if usage.input_tokens is not None:
            self.emit("tokens.consumed", usage.input_tokens, direction="input")
        if usage.output_tokens is not None:
            self.emit("tokens.consumed", usage.output_tokens, direction="output")
        if profile is not None:
            with suppress(Exception):
                inputs, outputs = calculate_usage_cost(usage, profile)
                if inputs is not None and outputs is not None:
                    self.emit("cost.estimated", float(inputs + outputs))
