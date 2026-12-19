import asyncio
import json
import tracemalloc
from collections import defaultdict
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import aclosing
from dataclasses import dataclass
from statistics import median
from time import perf_counter

import httpx

from lre.context import ContextManager
from lre.core.circuit import CircuitBreakerPolicy
from lre.core.engine import ReliabilityEngine
from lre.core.exceptions import GuardrailViolationError, ProviderUnavailableError
from lre.core.models import (
    GenerateRequest,
    GenerateResponse,
    Message,
    MessageRole,
    RoutingStrategy,
    Usage,
)
from lre.guardrails import ExecutionGuardrails, GuardrailPolicy
from lre.observability.tracing import NullTracer
from lre.providers import ProviderAdapter
from lre.routing import ModelProfile, ModelRouter
from scripts.validation import Target, counts

type Stream = AsyncGenerator[tuple[str, Usage | None]]


class Metrics(NullTracer):
    def __init__(self) -> None:
        self.events: dict[str, float] = defaultdict(float)

    def record_metric(self, name: str, value: float, attributes: Mapping[str, str]) -> None:
        self.events[name] += value


def history(size: int) -> tuple[list[Message], list[Message], float]:
    if not 6 <= size <= 64 or size % 2:
        raise ValueError("Use an even message count between 6 and 64")
    manager = ContextManager(
        lambda msgs: sum(len(m.content.split()) + 4 for m in msgs), additive_tokens=True
    )
    manager.create_session("demo", "trial")
    messages = [
        Message(
            role=MessageRole.SYSTEM,
            content="The secret code is LIME. Reply only with this code when asked.",
        )
    ]
    for i in range(size // 2 - 1):
        messages.extend(
            [
                Message(role=MessageRole.USER, content=f"Log entry {i}."),
                Message(role=MessageRole.ASSISTANT, content="Entry recorded."),
            ]
        )
    messages.append(
        Message(role=MessageRole.USER, content="What is the secret code? One word only.")
    )
    for i, message in enumerate(messages):
        manager.append("demo", "trial", message, critical=i in (0, size - 1))
    budget = sum(len(m.content.split()) + 4 for m in [messages[0], *messages[-3:]])
    start = perf_counter()
    compact = manager.compact("demo", "trial", max_tokens=budget)
    return messages, list(compact.messages), (perf_counter() - start) * 1000


def profile(name: str, model: str, latency: float) -> ModelProfile:
    return ModelProfile(
        provider=name,
        model=model,
        input_cost_per_million=0,
        output_cost_per_million=0,
        expected_latency_ms=latency,
        pricing_version="local-api-only",
    )


def query(messages: list[Message], model: str) -> GenerateRequest:
    return GenerateRequest(
        model=model,
        messages=messages,
        max_tokens=12,
        temperature=0,
        routing_strategy=RoutingStrategy.ESTIMATED_COST,
    )


@dataclass
class Sample:
    mode: str
    messages: int
    ms: float
    ttft_ms: float
    inputs: int
    outputs: int
    peak_kib: float
    recalled: bool
    compact_ms: float

    @property
    def tokens_sec(self) -> float:
        return self.outputs * 1000 / self.ms


async def direct(client: httpx.AsyncClient, target: Target, request: GenerateRequest) -> Stream:
    body = {
        "model": target.model,
        "messages": [m.model_dump(mode="json") for m in request.messages],
        "stream": True,
        "think": False,
        "options": {"num_predict": request.max_tokens, "temperature": request.temperature},
    }
    async with client.stream("POST", target.url + "/api/chat", json=body) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line:
                continue
            event = json.loads(line)
            if "error" in event:
                raise ValueError("Ollama error")
            if text := event.get("message", {}).get("content"):
                yield text, None
            if event.get("done"):
                yield (
                    "",
                    Usage(
                        input_tokens=event.get("prompt_eval_count"),
                        output_tokens=event.get("eval_count"),
                    ),
                )
                return
    raise ValueError("Incomplete Ollama stream")


async def managed(engine: ReliabilityEngine, request: GenerateRequest) -> Stream:
    async with aclosing(engine.generate_stream(request)) as events:
        async for event in events:
            if event.usage and not event.routing_decision:
                raise ValueError("No routing decision")
            yield event.content or "", event.usage


async def sample(
    mode: str, request: GenerateRequest, stream: Stream, compact_ms: float = 0
) -> Sample:
    text = ""
    first = None
    usage = None
    tracing = tracemalloc.is_tracing()
    if not tracing:
        tracemalloc.start()
    start = perf_counter()
    try:
        async with asyncio.timeout(35), aclosing(stream):
            async for chunk, reported in stream:
                if chunk and first is None:
                    first = perf_counter()
                text += chunk
                if reported:
                    usage = reported
        elapsed = perf_counter() - start
        peak = tracemalloc.get_traced_memory()[1] / 1024
    finally:
        if not tracing:
            tracemalloc.stop()
    if first is None or not usage:
        raise ValueError("Missing text or usage")
    inputs, outputs = counts(usage)
    return Sample(
        mode,
        len(request.messages),
        elapsed * 1000 + compact_ms,
        (first - start) * 1000 + compact_ms,
        inputs,
        outputs,
        peak,
        text.strip().upper().rstrip(".") == "LIME",
        compact_ms,
    )


async def benchmark(
    target: Target,
    client: httpx.AsyncClient,
    rounds: int,
    size: int,
    show: Callable[[Sample], None] | None = None,
) -> list[Sample]:
    if not 1 <= rounds <= 10 or target.name != "ollama":
        raise ValueError("Choose 1 to 10 local rounds")
    full, short, _ = history(size)
    metrics = Metrics()
    engine = ReliabilityEngine(
        {"ollama": target.build(client)},
        router=ModelRouter([profile("ollama", target.model, 1)]),
        tracer=metrics,
    )
    rows = []
    try:
        for prompt in (short, full):
            warm = query(prompt, target.model)
            await sample("warmup", warm, direct(client, target, warm))
        for index in range(rounds):
            modes = ["direct", "lre", "compact"]
            if index % 2:
                modes.reverse()
            for mode in modes:
                messages = full
                cost = 0.0
                if mode == "compact":
                    _, messages, cost = history(size)
                request = query(messages, target.model)
                stream = (
                    direct(client, target, request)
                    if mode == "direct"
                    else managed(engine, request)
                )
                row = await sample(mode, request, stream, cost)
                rows.append(row)
                if show:
                    show(row)
        if "lre.tokens.consumed" not in metrics.events:
            raise ValueError("Missing usage metrics")
        return rows
    finally:
        await engine.aclose()


def summary(rows: list[Sample]) -> dict[str, float]:
    def mid(mode: str, key: str) -> float:
        return median(float(getattr(row, key)) for row in rows if row.mode == mode)

    return {
        "lre_minus_direct_ms": round(mid("lre", "ms") - mid("direct", "ms"), 2),
        "input_saved_pct": round(100 * (1 - mid("compact", "inputs") / mid("lre", "inputs")), 2),
        "compact_ms": round(mid("compact", "compact_ms"), 3),
        "recall_passed": sum(r.recalled for r in rows),
    }


class Fault(ProviderAdapter):
    name = "simulated"
    calls = 0

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        self.calls += 1
        raise ProviderUnavailableError("Controlled failure")


async def recovery(
    target: Target, client: httpx.AsyncClient, log: Callable[[str], None] | None = None
) -> tuple[int, int]:
    fault = Fault()
    metrics = Metrics()
    engine = ReliabilityEngine(
        {fault.name: fault, "ollama": target.build(client)},
        router=ModelRouter(
            [profile(fault.name, target.model, 1), profile("ollama", target.model, 2)]
        ),
        circuit_breaker=CircuitBreakerPolicy(failure_threshold=1, recovery_timeout_seconds=120),
        tracer=metrics,
        guardrails=ExecutionGuardrails(GuardrailPolicy(max_output_tokens=12)),
    )
    req = query([Message(role=MessageRole.USER, content="Say OK")], target.model)
    try:
        try:
            await engine.generate(req.model_copy(update={"max_tokens": 13}))
        except GuardrailViolationError:
            if log:
                log("Guardrail  | 13 > 12 tokens | blocked")
        else:
            raise ValueError("Guardrail did not block")
        for expected in ([fault.name, "ollama"], ["ollama"]):
            response = await engine.generate(req)
            decision = response.routing_decision
            if (
                not response.content.strip()
                or not decision
                or [a.provider for a in decision.attempts] != expected
            ):
                raise ValueError("Unexpected fallback")
            if log:
                log(" -> ".join(f"{a.provider} ({a.outcome})" for a in decision.attempts))
        if (
            fault.calls != 1
            or metrics.events["lre.circuit_breaker.transitions"] != 1
            or metrics.events["lre.fallback.count"] != 1
        ):
            raise ValueError("Circuit did not open")
        return fault.calls, 2
    finally:
        await engine.aclose()


async def session_check(target: Target, client: httpx.AsyncClient) -> bool:
    manager = ContextManager(lambda messages: sum(len(m.content.encode()) + 3 for m in messages))
    manager.create_session("demo", "memory")
    manager.append(
        "demo",
        "memory",
        Message(
            role=MessageRole.SYSTEM, content="The secret code is LIME. Answer only with the code."
        ),
        critical=True,
    )
    engine = ReliabilityEngine(
        {"ollama": target.build(client)},
        router=ModelRouter([profile("ollama", target.model, 1)]),
        context_manager=manager,
    )
    execution = ExecutionGuardrails().begin()
    try:
        req = query(
            [Message(role=MessageRole.USER, content="What is the secret code?")], target.model
        )
        async with aclosing(engine.generate_stream(req)) as stream:
            first = await anext(stream)
            if first.event_type != "chunk":
                return False
        response = await engine.generate(
            req, execution=execution, tenant_id="demo", session_id="memory", context_max_tokens=512
        )
        stored = manager.get_messages("demo", "memory")
        inputs, outputs = counts(response.usage)
        return (
            len(stored) == 3
            and stored[-1].content == response.content
            and response.content.strip().upper().rstrip(".") == "LIME"
            and execution.total_tokens == inputs + outputs
            and execution.estimated_cost_usd == 0
        )
    finally:
        await engine.aclose()
