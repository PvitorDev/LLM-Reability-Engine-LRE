import argparse
import asyncio
import getpass
import hashlib
import json
import logging
import os
from collections.abc import AsyncGenerator, Mapping
from contextlib import AbstractContextManager, aclosing
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from time import perf_counter, sleep
from typing import Any

import httpx

from lre.context import ContextManager
from lre.core.engine import ReliabilityEngine
from lre.core.exceptions import GuardrailViolationError
from lre.core.models import GenerateRequest, Message, MessageRole, RoutingStrategy
from lre.guardrails import ExecutionGuardrails, GuardrailPolicy
from lre.observability.tracing import NullTracer, Span, TraceAttribute
from lre.providers import GeminiProvider
from lre.routing import ModelProfile, ModelRouter

MODELS = ("gemini-3.1-flash-lite", "gemini-3.5-flash-lite")
RATES = {MODELS[0]: [0.25, 1.50], MODELS[1]: [0.30, 2.50]}
EXPECTED = "ORBIT|CORAL|CEDAR"
LIMIT = 96
BASE = GeminiProvider.endpoint + "/models/"
POLICY = GuardrailPolicy(
    max_output_tokens=LIMIT,
    max_total_tokens=2048,
    max_cost_usd=0.001,
    max_calls=1,
    max_iterations=1,
    timeout_seconds=40,
)
type Record = dict[str, Any]


def check(ok: object, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def history(n: int, padding: int) -> list[Message]:
    facts = {
        1: "Launch project is ORBIT.",
        n // 2: "Approval color is CORAL.",
        n - 2: "Deployment site is CEDAR.",
    }
    messages = []
    for i in range(n):
        text = facts.get(
            i,
            f"Review ticket {i} for service {i % 7}. Check the deployment logs, "
            f"verify the latest response time and record any changes to the queue.",
        )
        if i == 0:
            text += " log" * padding
        messages.extend(
            [
                Message(role=MessageRole.USER, content=text),
                Message(
                    role=MessageRole.ASSISTANT,
                    content="Recorded."
                    if i in facts
                    else f"Ticket {i} reviewed. The service is healthy and the queue is empty.",
                ),
            ]
        )
    messages.append(
        Message(
            role=MessageRole.USER,
            content="Return launch project, approval color and deployment site "
            "in this order. Only three uppercase words separated by | with no spaces.",
        )
    )
    return messages


def compact(full: list[Message]) -> tuple[list[Message], float]:
    start = perf_counter()
    manager = ContextManager(
        lambda items: sum(4 + len(m.content.split()) for m in items), additive_tokens=True
    )
    manager.create_session("audit", "gemini")
    n = len(full) // 2
    for i, m in enumerate(full):
        manager.append("audit", "gemini", m, critical=i // 2 in (1, n // 2, n - 2, n))
    window = manager.compact("audit", "gemini", max_tokens=500)
    selected: list[Message] = []
    for m in window.messages:
        if m.role == MessageRole.ASSISTANT and (not selected or selected[-1].role == m.role):
            continue
        selected.append(m)
    check(
        selected[-1] == full[-1] and all(x in str(selected) for x in EXPECTED.split("|")),
        "Lost critical fact",
    )
    return selected, (perf_counter() - start) * 1000


def body(messages: list[Message]) -> Record:
    return {
        "contents": [
            {
                "role": "user" if m.role == MessageRole.USER else "model",
                "parts": [{"text": m.content}],
            }
            for m in messages
        ],
        "generationConfig": {"maxOutputTokens": LIMIT, "temperature": 0.0},
    }


def price(model: str, inputs: int, outputs: int) -> float:
    a, b = RATES[model]
    return round((a * inputs + b * outputs) / 1e6, 10)


class Trace(NullTracer):
    def __init__(self) -> None:
        self.metrics: list[Record] = []
        self.spans: list[str] = []

    def record_metric(self, name: str, value: float, attributes: Mapping[str, str]) -> None:
        self.metrics.append(dict(name=name, value=value, tags=dict(attributes)))

    def start_span(
        self, name: str, attributes: Mapping[str, TraceAttribute] | None = None
    ) -> AbstractContextManager[Span]:
        self.spans.append(name)
        return super().start_span(name, attributes)


class Capture(GeminiProvider):
    calls = 0
    block = True
    payload_hash = ""
    usage: Record
    finish = ""
    version = ""

    async def post_stream_lines(
        self, path: str, payload: Record, *, headers: dict[str, str] | None = None
    ) -> AsyncGenerator[str]:
        self.calls += 1
        check(
            not self.block
            and self.calls == 1
            and path == f"/models/{MODELS[0]}:streamGenerateContent?alt=sse",
            "Unexpected dispatch",
        )
        self.payload_hash = digest(payload)
        async with aclosing(super().post_stream_lines(path, payload, headers=headers)) as lines:
            async for line in lines:
                if line.startswith("data:"):
                    event = json.loads(line[5:])
                    if "usageMetadata" in event:
                        self.usage = event["usageMetadata"]
                    self.version = event.get("modelVersion", self.version)
                    if event.get("candidates"):
                        self.finish = event["candidates"][0].get("finishReason", "")
                yield line


def build(
    client: httpx.AsyncClient, key: str, counts: dict[str, int], trace: Trace
) -> tuple[ReliabilityEngine, Capture]:
    provider = Capture(client=client, api_key=key)
    profiles = [
        ModelProfile(
            provider="gemini",
            model=model,
            pricing_version="google-standard-text",
            input_cost_per_million=a,
            output_cost_per_million=b,
            expected_latency_ms=1000,
        )
        for model, (a, b) in reversed(list(RATES.items()))
    ]
    engine = ReliabilityEngine(
        {"gemini": provider},
        router=ModelRouter(profiles),
        input_token_counter=lambda r: counts[str(r.model)],
        tracer=trace,
        max_fallbacks=0,
    )
    return engine, provider


def request(messages: list[Message]) -> GenerateRequest:
    return GenerateRequest(
        messages=messages,
        max_tokens=LIMIT,
        temperature=0,
        routing_strategy=RoutingStrategy.ESTIMATED_COST,
    )


async def probes(
    client: httpx.AsyncClient, key: str, messages: list[Message], counts: dict[str, int]
) -> Record:
    trace = Trace()
    engine, provider = build(client, key, counts, trace)
    results: Record = {}
    req = request(messages)
    try:
        for code, policy in [
            ("max_output_tokens", GuardrailPolicy(max_output_tokens=1)),
            ("max_total_tokens", GuardrailPolicy(max_total_tokens=LIMIT)),
            ("max_cost_usd", GuardrailPolicy(max_cost_usd=1e-10)),
            ("repeated_request", GuardrailPolicy()),
            ("max_iterations", GuardrailPolicy(max_iterations=1)),
            ("max_calls", GuardrailPolicy(max_calls=1)),
        ]:
            execution = ExecutionGuardrails(policy).begin()
            if code in ("repeated_request", "max_iterations"):
                execution.start_iteration(req)
            if code == "max_calls":
                execution.before_provider_call()
            try:
                async for _ in engine.generate_stream(req, execution=execution):
                    raise ValueError("Guardrail dispatched")
            except GuardrailViolationError as exc:
                check(exc.code == code, f"Unexpected block {exc.code}")
                results[code] = exc.code
            else:
                raise ValueError("Expected block")
        return dict(blocks=results, dispatches=provider.calls, metrics=trace.metrics)
    finally:
        await engine.aclose()


async def count(client: httpx.AsyncClient, key: str, model: str, messages: list[Message]) -> int:
    r = await client.post(
        BASE + model + ":countTokens",
        headers={"x-goog-api-key": key},
        json={"contents": body(messages)["contents"]},
    )
    r.raise_for_status()
    return int(r.json()["totalTokens"])


async def calibrate(client: httpx.AsyncClient, key: str) -> tuple[int, int]:
    n, pad = 120, 0
    for _ in range(7):
        total = await count(client, key, MODELS[0], history(n, pad))
        print(f"  countTokens   {total:>6} / 10000", flush=True)
        if total == 10000:
            return n, pad
        if not pad and abs(total - 10000) > 200:
            n = max(30, min(320, int(n * 9900 / total)))
        else:
            pad += 10000 - total
            if pad < 0:
                n -= 2
                pad = 0
    raise ValueError("Failed to calibrate 10000 tokens")


async def measure(
    mode: str, client: httpx.AsyncClient, key: str, full: list[Message], counts: dict[str, int]
) -> Record:
    trace = Trace()
    engine, provider = build(client, key, counts, trace)
    execution = ExecutionGuardrails(POLICY).begin()
    extra: Record = {}
    text = ""
    first = 0.0
    usage: Record = {}
    model = MODELS[0]
    finish = ""
    start = perf_counter()
    try:
        if mode == "direct":
            messages = full
            payload = body(full)
            async with client.stream(
                "POST",
                BASE + model + ":streamGenerateContent?alt=sse",
                json=payload,
                headers={"x-goog-api-key": key},
            ) as r:
                r.raise_for_status()
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    event = json.loads(line[5:])
                    model = event.get("modelVersion", model)
                    candidate = event["candidates"][0]
                    for part in candidate.get("content", {}).get("parts", []):
                        if part.get("text") and not part.get("thought"):
                            first = first or perf_counter()
                            text += part["text"]
                    if candidate.get("finishReason"):
                        finish = candidate["finishReason"]
                        usage = event["usageMetadata"]
                        break
            payload_hash = digest(payload)
        else:
            messages, elapsed = compact(full)
            provider.block = False
            async with aclosing(
                engine.generate_stream(request(messages), execution=execution)
            ) as events:
                async for chunk in events:
                    if chunk.content:
                        first = first or perf_counter()
                        text += chunk.content
                    if chunk.routing_decision:
                        extra["decision"] = chunk.routing_decision.model_dump(mode="json")
            model = provider.version
            usage = provider.usage
            payload_hash = provider.payload_hash
            finish = provider.finish
            extra.update(
                compaction_ms=elapsed,
                ledger_usd=execution.estimated_cost_usd,
                ledger_tokens=execution.total_tokens,
                metrics=trace.metrics,
                spans=trace.spans,
            )
        end = perf_counter()
        inputs = usage["promptTokenCount"]
        outputs = usage["candidatesTokenCount"] + usage.get("thoughtsTokenCount", 0)
        return dict(
            mode=mode,
            model=model,
            messages=len(messages),
            inputs=inputs,
            outputs=outputs,
            usage=usage,
            finish=finish,
            answer=text.strip(),
            ms=round(1000 * (end - start), 3),
            ttft_ms=round(1000 * (first - start), 3),
            usd=price(MODELS[0], inputs, outputs),
            payload_hash=payload_hash,
            **extra,
        )
    finally:
        await engine.aclose()


def verify(data: Record) -> None:
    check(data["complete"] and 1 <= data["rounds"] <= 4, "Incomplete")
    full = history(data["pairs"], data["padding"])
    short, _ = compact(full)
    check(data["rates"] == RATES and data["policy"] == POLICY.model_dump(), "Policy mismatch")
    check(
        data["history"] == body(full)["contents"] and data["selected"] == body(short)["contents"],
        "History mismatch",
    )
    counts = data["counts"]
    expected = {m: price(m, counts[m], LIMIT) for m in MODELS}
    check(
        data["ranking"] == expected and min(expected, key=lambda m: expected[m]) == MODELS[0],
        "Ranking",
    )
    guard = data["guards"]
    codes = set(
        "max_output_tokens max_total_tokens max_cost_usd "
        "repeated_request max_iterations max_calls".split()
    )
    check(guard["blocks"] == {k: k for k in codes} and guard["dispatches"] == 0, "Guardrail")
    check(
        sum(m["value"] for m in guard["metrics"] if m["name"] == "lre.guardrails.blocked")
        == len(codes),
        "Block telemetry",
    )
    check(len(data["runs"]) == data["rounds"] * 2, "Round count")
    for i, row in enumerate(data["runs"]):
        direct = i % 4 in (0, 3)
        messages = full if direct else short
        check(row["mode"] == ("direct" if direct else "lre") and row["model"] == MODELS[0], "Model")
        check(
            row["payload_hash"] == digest(body(messages)) and row["messages"] == len(messages),
            "Payload mismatch",
        )
        check(row["answer"] == EXPECTED and row["finish"] == "STOP", "Recall or termination")
        check(0 < row["ttft_ms"] <= row["ms"], "Latency")
        meta = row["usage"]
        x, y = row["inputs"], row["outputs"]
        check(
            x == meta["promptTokenCount"] == (10000 if direct else counts[MODELS[0]]), "Input count"
        )
        check(
            y == meta["candidatesTokenCount"] + meta.get("thoughtsTokenCount", 0)
            and 0 < y <= LIMIT,
            "Output count",
        )
        check(meta["totalTokenCount"] == x + y and row["usd"] == price(MODELS[0], x, y), "Cost")
        if direct:
            continue
        check(
            row["decision"]["selected_model"] == MODELS[0]
            and row["decision"]["strategy"] == "estimated_cost",
            "Router",
        )
        check(
            x + y == row["ledger_tokens"]
            and x + y <= 2048
            and row["ledger_usd"] == row["usd"] <= 0.001,
            "Ledger",
        )
        check(
            {"lre.generate_stream", "lre.routing.plan", "lre.provider.generate_stream"}
            <= set(row["spans"]),
            "Spans",
        )
        metrics = row["metrics"]

        def values(name: str, metrics: list[Record] = metrics) -> list[float]:
            return [m["value"] for m in metrics if m["name"] == "lre." + name]

        check(
            values("requests.active") == [1, -1] and sum(values("provider.latency")) > 0,
            "Provider metrics",
        )
        check(
            values("tokens.consumed") == [x, y] and values("cost.estimated") == [row["usd"]],
            "Usage metrics",
        )


def display(row: Record) -> None:
    print(
        f"  {row['mode'].upper():<8} {row['inputs']:>6} {row['outputs']:>5} "
        f"{row['ttft_ms']:>9.1f} {row['ms']:>9.1f}  {row['usd']:.8f}  {row['answer']}",
        flush=True,
    )


def show(data: Record, replay: bool) -> None:
    verify(data)
    print("\n" + "=" * 82)
    print(
        "  GEMINI   /   10K    |    " + ("REPLAY" if replay else "LIVE") + "    |    " + data["utc"]
    )
    print("=" * 82)
    print("  ROUTER    Estimated USD per compact request with output limit")
    for model, amount in data["ranking"].items():
        print(f"  {model:28} {amount:.8f}  " + ("SELECTED" if model == MODELS[0] else ""))
    print("  GUARDS    6/6 blocked before dispatch | 0 generation calls")
    print("  TRACES    routing + provider + stream | token and USD ledger verified")
    print("  CONTEXT   3 pinned facts | deterministic synthetic support tickets")
    print("-" * 82)
    print("  MODE         IN   OUT   TTFT ms  TOTAL ms  USD list    RECALL")
    for row in data["runs"]:
        if replay:
            sleep(0.65)
        display(row)
    print("-" * 82)
    for mode in ("direct", "lre"):
        rows = [r for r in data["runs"] if r["mode"] == mode]
        print(
            f"  {mode.upper():<8} {rows[0]['inputs']:>6} tokens  "
            f"{median(r['ms'] for r in rows):>8.1f} ms median  "
            f"{sum(r['usd'] for r in rows):.8f} USD total"
        )
    print(
        f"  INPUT REDUCTION   {100 - data['counts'][MODELS[0]] / 100:.2f}%    |    "
        f"RECALL {len(data['runs'])}/{len(data['runs'])}"
    )
    print("  VERIFIED    Standard list estimates, not billed amounts")


async def audit(client: httpx.AsyncClient, key: str, path: Path, rounds: int, delay: float) -> None:
    check(1 <= rounds <= 4 and not path.exists(), "Invalid rounds or file already exists")
    n, pad = await calibrate(client, key)
    full = history(n, pad)
    short, _ = compact(full)
    counts = {m: await count(client, key, m, short) for m in MODELS}
    check(all(LIMIT <= x < 1800 for x in counts.values()), "Compact count")
    ranking = {m: price(m, counts[m], LIMIT) for m in MODELS}
    guards = await probes(client, key, short, counts)
    check(guards["dispatches"] == 0 and len(guards["blocks"]) == 6, "Unsafe guardrail")
    print("  Guards OK | compact", counts, "| prices", ranking, flush=True)
    data: Record = dict(
        utc=datetime.now(UTC).isoformat(),
        pairs=n,
        padding=pad,
        rounds=rounds,
        complete=False,
        history=body(full)["contents"],
        selected=body(short)["contents"],
        counts=counts,
        rates=RATES,
        ranking=ranking,
        guards=guards,
        policy=POLICY.model_dump(),
        runs=[],
        source="https://aistudio.google.com/docs/pricing",
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    with path.open("x") as handle:
        json.dump(data, handle)
    for i in range(rounds):
        for mode in ("direct", "lre") if i % 2 == 0 else ("lre", "direct"):
            if data["runs"]:
                await asyncio.sleep(delay)
            async with asyncio.timeout(50):
                row = await measure(mode, client, key, full, counts)
            data["runs"].append(row)
            display(row)
            path.write_text(json.dumps(data, indent=2), encoding="utf8")
    data["complete"] = True
    verify(data)
    path.write_text(json.dumps(data, indent=2), encoding="utf8")
    show(data, False)


async def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--live", type=Path)
    group.add_argument("--replay", type=Path)
    parser.add_argument("--rounds", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    if args.replay:
        show(json.loads(args.replay.read_text(encoding="utf8")), True)
        return
    key = os.getenv("LRE_GEMINI_API_KEY") or getpass.getpass("Gemini key:")
    async with httpx.AsyncClient(timeout=40, trust_env=False) as client:
        await audit(client, key, args.live, args.rounds, 8)


if __name__ == "__main__":
    logging.getLogger("lre").setLevel(logging.ERROR)
    try:
        asyncio.run(main())
    except httpx.HTTPStatusError as exc:
        raise SystemExit(f"HTTP {exc.response.status_code}") from None
