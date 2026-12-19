import argparse
import asyncio
import gc
import json
import math
import platform
import statistics
import tracemalloc
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter, process_time
from typing import Any

import httpx

from lre.api.app import create_app
from lre.config.settings import LRESettings
from lre.core.engine import ReliabilityEngine
from lre.core.models import (
    ExecutionStatus,
    GenerateRequest,
    GenerateResponse,
    Message,
    MessageRole,
    RoutingStrategy,
    Usage,
)
from lre.providers import ProviderAdapter
from lre.routing import ModelProfile, ModelRouter


class Probe(ProviderAdapter):
    name = "ollama"

    def __init__(self, delay: float) -> None:
        self.delay = delay
        self.active = 0
        self.peak = 0

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        self.active += 1
        self.peak = max(self.active, self.peak)
        try:
            if self.delay:
                await asyncio.sleep(self.delay)
            return GenerateResponse(
                provider=self.name,
                model="probe",
                content="OK",
                status=ExecutionStatus.COMPLETED,
                usage=Usage(input_tokens=len(request.messages[0].content.split()), output_tokens=1),
            )
        finally:
            self.active -= 1


def percentile(values: list[float], p: int) -> float:
    if not values or not 0 < p <= 100:
        raise ValueError("Missing samples or invalid percentile")
    return round(sorted(values)[math.ceil(len(values) * p / 100) - 1], 4)


async def exercise(
    concurrency: int, waves: int, workers: int, queue: int, delay: float, *, memory_batches: int = 0
) -> dict[str, Any]:
    probe = Probe(delay)
    settings = LRESettings.model_validate(
        dict(
            ollama_model="probe",
            log_level="WARNING",
            max_concurrent_requests=workers,
            max_queued_requests=queue,
            api_auth_token=None,
            host="127.0.0.1",
            otel_enabled=False,
            circuit_breaker=None,
            queue_timeout_seconds=10,
            request_timeout_seconds=20,
        )
    )
    app = create_app(settings, provider_factory=lambda _: {"ollama": probe})
    samples = []
    rejected = 0
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):

        async def send() -> bool:
            nonlocal rejected
            started = perf_counter()
            response = await client.post(
                "/generate",
                json={"provider": "ollama", "messages": [{"role": "user", "content": "ping"}]},
            )
            if response.status_code == 503:
                rejected += 1
                return False
            response.raise_for_status()
            if response.json()["content"] != "OK":
                raise RuntimeError("Bad provider output")
            samples.append((perf_counter() - started) * 1000)
            return True

        if not await send():
            raise RuntimeError("Warmup failed")
        samples.clear()
        if memory_batches:
            retained = []
            owned = not tracemalloc.is_tracing()
            if owned:
                tracemalloc.start()
            try:
                for _ in range(memory_batches):
                    for _ in range(waves):
                        await asyncio.gather(*(send() for _ in range(concurrency)))
                    samples.clear()
                    await asyncio.sleep(0)
                    gc.collect()
                    retained.append(tracemalloc.get_traced_memory()[0])
                if rejected or probe.active:
                    raise RuntimeError("Incomplete memory probe")
                return dict(
                    requests=concurrency * waves * memory_batches,
                    retained_python_bytes=retained,
                    peak_python_bytes=tracemalloc.get_traced_memory()[1],
                )
            finally:
                if owned:
                    tracemalloc.stop()
        start = perf_counter()
        cpu = process_time()
        for _ in range(waves):
            await asyncio.gather(*(send() for _ in range(concurrency)))
        seconds = perf_counter() - start
        cpu_seconds = process_time() - cpu
        ok = len(samples)
        stats = {f"p{p}_ms": percentile(samples, p) for p in (50, 95, 99)}
        recovered = await send()
        if (
            not recovered
            or probe.active
            or probe.peak > workers
            or ok + rejected != concurrency * waves
        ):
            raise RuntimeError("Admission accounting failed")
        return dict(
            concurrency=concurrency,
            waves=waves,
            workers=workers,
            queue=queue,
            delay_ms=delay * 1000,
            ok=ok,
            rejected=rejected,
            peak=probe.peak,
            active_after=probe.active,
            recovered=recovered,
            rps=round(ok / seconds, 2),
            cpu_seconds=round(cpu_seconds, 4),
            duration_s=round(seconds, 4),
            **stats,
        )


async def overhead(units: int, repeats: int) -> dict[str, Any]:
    provider = Probe(0)
    profile = ModelProfile(
        provider="ollama",
        model="probe",
        input_cost_per_million=0,
        output_cost_per_million=0,
        pricing_version="simulation",
        expected_latency_ms=1,
    )
    engine = ReliabilityEngine(
        {"ollama": provider},
        router=ModelRouter([profile]),
        input_token_counter=lambda r: len(r.messages[0].content.split()),
    )
    request = GenerateRequest(
        provider="ollama",
        model="probe",
        messages=[Message(role=MessageRole.USER, content="ping " * units)],
        routing_strategy=RoutingStrategy.ESTIMATED_COST,
        max_tokens=1,
    )
    differences = []
    try:
        await engine.generate(request)
        for i in range(repeats):
            times = {}
            for name in ("direct", "sdk") if i % 2 else ("sdk", "direct"):
                start = perf_counter()
                if name == "sdk":
                    await engine.generate(request)
                else:
                    await provider.generate(request)
                times[name] = (perf_counter() - start) * 1000
            differences.append(times["sdk"] - times["direct"])
    finally:
        await engine.aclose()
    return dict(
        units=units,
        samples=repeats,
        median_ms=round(statistics.median(differences), 4),
        p95_ms=percentile(differences, 95),
        p99_ms=percentile(differences, 99),
    )


async def memory_probe(batches: int = 10, waves: int = 8) -> dict[str, Any]:
    return await exercise(25, waves, 16, 32, 0.005, memory_batches=batches)


async def run() -> dict[str, Any]:
    rows = []
    for n in [1, 5, 10, 25, 50, 100]:
        row = await exercise(n, max(5, math.ceil(200 / n)), 16, 100, 0.005)
        if row["rejected"]:
            raise RuntimeError("Unexpected rejection")
        print(row, flush=True)
        rows.append(row)
    overload = await exercise(100, 3, 16, 32, 0.025)
    if not overload["rejected"]:
        raise RuntimeError("Saturation not observed")
    deltas = [await overhead(n, 200) for n in (100, 500, 1000, 2000, 4000)]
    retained = []
    tracemalloc.start()
    try:
        for _ in range(5):
            await exercise(25, 8, 16, 32, 0.005)
            await asyncio.sleep(0)
            gc.collect()
            retained.append(tracemalloc.get_traced_memory()[0])
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return dict(
        utc=datetime.now(UTC).isoformat(),
        python=platform.python_version(),
        os=platform.system(),
        source="in-process ASGI, simulated provider",
        load=rows,
        single_instance=await memory_probe(),
        overload=overload,
        paired_sdk_overhead=deltas,
        peak_python_bytes=peak,
        retained_python_bytes=retained,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    with args.report.open("x", encoding="utf8") as handle:
        json.dump(asyncio.run(run()), handle, indent=2)
        handle.write("\n")
