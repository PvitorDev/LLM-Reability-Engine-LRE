from __future__ import annotations

from collections.abc import Mapping
from contextlib import AbstractContextManager, nullcontext
from typing import Protocol

TraceAttribute = str | int | float | bool


class Span(Protocol):
    def set_attribute(self, name: str, value: TraceAttribute) -> None: ...

    def set_error(self, error_type: str) -> None: ...


class Tracer(Protocol):
    def start_span(
        self,
        name: str,
        attributes: Mapping[str, TraceAttribute] | None = None,
    ) -> AbstractContextManager[Span]: ...


class _NullSpan:
    def set_attribute(self, name: str, value: TraceAttribute) -> None:
        return None

    def set_error(self, error_type: str) -> None:
        return None


class NullTracer:
    def start_span(
        self,
        name: str,
        attributes: Mapping[str, TraceAttribute] | None = None,
    ) -> AbstractContextManager[Span]:
        return nullcontext(_NullSpan())
