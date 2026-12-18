import os
import subprocess
import sys
from pathlib import Path

import pytest

from lre.observability import OpenTelemetryTracer


def test_import_lre_does_not_require_opentelemetry() -> None:
    repository_root = Path(__file__).resolve().parents[2]
    source_path = str(repository_root / "src")
    environment = os.environ.copy()
    existing_path = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = (
        source_path
        if not existing_path
        else os.pathsep.join((source_path, existing_path))
    )
    script = """
import builtins
original_import = builtins.__import__
def import_without_otel(name, globals=None, locals=None, fromlist=(), level=0):
    if name == "opentelemetry" or name.startswith("opentelemetry."):
        raise ModuleNotFoundError("OpenTelemetry unavailable", name=name)
    return original_import(name, globals, locals, fromlist, level)
builtins.__import__ = import_without_otel
import lre
"""

    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        check=False,
        cwd=repository_root,
        env=environment,
        text=True,
    )

    assert result.returncode == 0, result.stderr


def test_missing_observability_extra_has_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from lre.observability import otel

    original_import_module = otel.importlib.import_module

    def import_without_otel(name: str, package: str | None = None) -> object:
        if name.startswith("opentelemetry"):
            raise ModuleNotFoundError("OpenTelemetry unavailable", name=name)
        return original_import_module(name, package)

    monkeypatch.setattr(otel.importlib, "import_module", import_without_otel)

    with pytest.raises(ImportError, match=r"llm-reliability-engine\[observability\]"):
        OpenTelemetryTracer()


def test_otel_adapter_exports_trace_and_content_free_metrics() -> None:
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    reader = InMemoryMetricReader()
    meter_provider = MeterProvider(metric_readers=[reader])
    tracer = OpenTelemetryTracer(
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
    )

    with tracer.start_span(
        "lre.test",
        {
            "lre.operation": "test",
            "prompt.content": "private prompt",
            "response.content": "private response",
            "credential": "must not be recorded",
        },
    ) as span:
        span.set_error("ValueError")

    finished_span = exporter.get_finished_spans()[0]
    assert finished_span.attributes == {
        "lre.operation": "test",
        "error.type": "ValueError",
    }

    metrics_data = reader.get_metrics_data()
    assert metrics_data is not None
    metrics = [
        metric
        for resource_metrics in metrics_data.resource_metrics
        for scope_metrics in resource_metrics.scope_metrics
        for metric in scope_metrics.metrics
    ]
    assert {metric.name for metric in metrics} == {
        "lre.span.duration",
        "lre.span.errors",
    }
    assert all(
        "private prompt" not in repr(metric.data)
        and "private response" not in repr(metric.data)
        and "must not be recorded" not in repr(metric.data)
        for metric in metrics
    )


def test_otel_content_attributes_require_explicit_adapter_opt_in() -> None:
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = OpenTelemetryTracer(
        tracer_provider=provider,
        include_content=True,
    )

    with tracer.start_span("lre.test", {"prompt.content": "explicit opt-in"}):
        pass

    assert (
        exporter.get_finished_spans()[0].attributes["prompt.content"]
        == "explicit opt-in"
    )
