import asyncio
from collections.abc import Awaitable, Callable
from decimal import Decimal

import pytest
from pydantic import ValidationError

from lre.benchmarking import (
    BenchmarkComparison,
    BenchmarkPolicy,
    BenchmarkRun,
    BenchmarkRunner,
    DeterministicSummary,
)
from lre.core.models import (
    ExecutionStatus,
    GenerateRequest,
    GenerateResponse,
    Message,
    MessageRole,
    Usage,
)
from lre.evaluation import (
    AssertionKind,
    DeterministicAssertion,
    EvaluationCase,
    EvaluationDataset,
    EvaluationEngine,
    EvaluationSource,
)
from lre.routing import ModelProfile

Generate = Callable[[GenerateRequest], Awaitable[GenerateResponse]]


def _dataset(source: EvaluationSource = EvaluationSource.REAL) -> EvaluationDataset:
    return EvaluationDataset(
        dataset_id="comparison-set",
        source=source,
        cases=(
            EvaluationCase(
                case_id="case-1",
                request=GenerateRequest(
                    messages=[
                        Message(role=MessageRole.USER, content="private benchmark prompt")
                    ]
                ),
                assertions=(
                    DeterministicAssertion(
                        name="contains-answer",
                        kind=AssertionKind.CONTAINS,
                        expected="answer",
                    ),
                ),
                semantic_reference="private expected answer",
            ),
        ),
    )


def _generator(output: str) -> Generate:
    async def generate(request: GenerateRequest) -> GenerateResponse:
        return GenerateResponse(
            content=output,
            provider="test",
            model="test-model",
            status=ExecutionStatus.COMPLETED,
            usage=Usage(input_tokens=10, output_tokens=20),
        )

    return generate


def _engine(output: str) -> EvaluationEngine:
    profile = ModelProfile(
        provider="test",
        model="test-model",
        pricing_version="pricing-2026-01",
        input_cost_per_million=2,
        output_cost_per_million=3,
        expected_latency_ms=100,
    )
    return EvaluationEngine(
        _generator(output),
        pricing_profiles={("test", "test-model"): profile},
    )


@pytest.mark.asyncio
async def test_benchmark_comparison_reports_deterministic_metrics_separately() -> None:
    comparison = await BenchmarkRunner().run(
        _dataset(),
        {
            "config-b": _engine("no match"),
            "config-a": _engine("answer found"),
        },
    )

    assert [run.configuration_id for run in comparison.runs] == [
        "config-a",
        "config-b",
    ]
    assert comparison.runs[0].deterministic.assertion_pass_rate == 1.0
    assert comparison.runs[1].deterministic.assertion_pass_rate == 0.0
    assert comparison.runs[0].report.usage_cost.estimated_cost_usd == Decimal("0.00008")
    assert comparison.runs[0].report.duration_seconds >= 0
    assert comparison.runs[0].report.content == ()


@pytest.mark.asyncio
async def test_benchmark_keeps_semantic_results_separate_and_nondeterministic() -> None:
    class FakeSemanticEvaluator:
        name = "injected-semantic"

        async def evaluate(
            self,
            case: EvaluationCase,
            response: GenerateResponse,
        ) -> float:
            return 0.8

    evaluator = EvaluationEngine(
        _generator("answer"),
        semantic_evaluator=FakeSemanticEvaluator(),
    )
    comparison = await BenchmarkRunner().run(
        _dataset(),
        {"config-a": evaluator},
    )
    run = comparison.runs[0]

    assert run.deterministic.assertions_passed == 1
    assert run.report.semantic_results[0].score == 0.8
    assert run.report.semantic_results[0].deterministic is False


@pytest.mark.asyncio
async def test_benchmark_comparison_rejects_mixed_sources() -> None:
    real = await BenchmarkRunner().run(
        _dataset(EvaluationSource.REAL),
        {"real-config": _engine("answer")},
    )
    simulated = await BenchmarkRunner().run(
        _dataset(EvaluationSource.SIMULATED),
        {"sim-config": _engine("answer")},
    )

    with pytest.raises(ValidationError, match="same source"):
        BenchmarkComparison(
            dataset_id="comparison-set",
            source=EvaluationSource.REAL,
            runs=(real.runs[0], simulated.runs[0]),
        )


@pytest.mark.asyncio
async def test_benchmark_requires_a_configuration() -> None:
    with pytest.raises(ValueError, match="At least one"):
        await BenchmarkRunner().run(_dataset(), {})


@pytest.mark.asyncio
async def test_benchmark_rejects_fabricated_deterministic_summary() -> None:
    comparison = await BenchmarkRunner().run(
        _dataset(),
        {"config-a": _engine("answer")},
    )
    run = comparison.runs[0]

    with pytest.raises(ValidationError, match="must match"):
        BenchmarkRun(
            configuration_id=run.configuration_id,
            report=run.report,
            deterministic=DeterministicSummary(
                case_count=1,
                generation_failures=0,
                assertions_passed=0,
                assertions_total=1,
                assertion_pass_rate=0.0,
            ),
        )


async def test_generation_failures_affect_overall_success() -> None:
    case = _dataset().cases[0]
    cases = tuple(case.model_copy(update={"case_id": str(i)}) for i in range(3))
    dataset = _dataset().model_copy(update={"cases": cases})
    calls = 0

    async def generate(request: GenerateRequest) -> GenerateResponse:
        nonlocal calls
        calls += 1
        if calls > 1:
            raise TimeoutError
        return await _generator("answer")(request)

    result = await BenchmarkRunner().run(dataset, {"partial": EvaluationEngine(generate)})
    summary = result.runs[0].deterministic
    assert summary.assertion_pass_rate == 1
    assert summary.successful_generations == 1
    assert summary.generation_success_rate == 1 / 3
    assert summary.overall_success_rate == 1 / 3
    assert summary.assertions_expected == 3
    assert summary.assertion_coverage == 1 / 3


@pytest.mark.asyncio
async def test_concurrent_benchmark_limits_work_and_preserves_order() -> None:
    active = peak = 0

    async def generate(request: GenerateRequest) -> GenerateResponse:
        nonlocal active, peak
        active += 1
        peak = max(active, peak)
        try:
            await asyncio.sleep(0.01 if request.max_tokens == 1 else 0)
            return await _generator(str(request.max_tokens))(request)
        finally:
            active -= 1

    case = _dataset().cases[0]
    dataset = _dataset().model_copy(
        update={
            "cases": tuple(
                case.model_copy(
                    update={
                        "case_id": str(n),
                        "request": case.request.model_copy(update={"max_tokens": n}),
                    }
                )
                for n in range(1, 4)
            )
        }
    )
    runner = BenchmarkRunner(policy=BenchmarkPolicy(max_concurrency=2))
    result = await runner.run(
        dataset,
        {"b": EvaluationEngine(generate), "a": EvaluationEngine(generate)},
        include_content=True,
    )
    assert peak == 2
    assert [r.configuration_id for r in result.runs] == ["a", "b"]
    for run in result.runs:
        assert [c.response_content for c in run.report.content] == ["1", "2", "3"]


@pytest.mark.asyncio
async def test_concurrent_benchmark_reserves_budget_before_generation() -> None:
    calls = 0

    async def generate(request: GenerateRequest) -> GenerateResponse:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0)
        raise RuntimeError

    configs = {key: EvaluationEngine(generate) for key in "abc"}
    policy = BenchmarkPolicy(max_concurrency=3, max_cost_usd=0.2)
    with pytest.raises(ValueError):
        await BenchmarkRunner(policy=policy).run(_dataset(), configs)
    assert calls == 0
    runner = BenchmarkRunner(policy=policy, estimate_cost=lambda key, case: Decimal("0.1"))
    result = await runner.run(_dataset(), configs)
    assert calls == 2
    assert [r.report.deterministic_results[0].generation_error_type for r in result.runs] == [
        "RuntimeError",
        "RuntimeError",
        "BenchmarkBudgetExceeded",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_fast", [True, False])
async def test_concurrent_benchmark_timeout_and_cleanup(fail_fast: bool) -> None:
    closed = asyncio.Event()

    async def hang(request: GenerateRequest) -> GenerateResponse:
        try:
            await asyncio.Event().wait()
            raise AssertionError
        finally:
            closed.set()

    runner = BenchmarkRunner(
        policy=BenchmarkPolicy(max_concurrency=2, timeout_seconds=0.03, fail_fast=fail_fast)
    )
    run = runner.run(_dataset(), {"a": EvaluationEngine(hang), "b": _engine("answer")})
    if fail_fast:
        with pytest.raises(RuntimeError, match="TimeoutError"):
            await run
    else:
        result = await run
        assert (
            result.runs[0].report.deterministic_results[0].generation_error_type == "TimeoutError"
        )
        assert result.runs[1].deterministic.successful_cases == 1
    assert closed.is_set()


@pytest.mark.asyncio
async def test_concurrent_benchmark_fail_fast_cancels_siblings() -> None:
    started = asyncio.Event()
    closed = asyncio.Event()

    async def generate(request: GenerateRequest) -> GenerateResponse:
        if started.is_set():
            raise ValueError
        started.set()
        try:
            await asyncio.Event().wait()
            raise AssertionError
        finally:
            closed.set()

    runner = BenchmarkRunner(policy=BenchmarkPolicy(max_concurrency=2, fail_fast=True))
    with pytest.raises(RuntimeError, match="ValueError"):
        await asyncio.wait_for(
            runner.run(_dataset(), {key: EvaluationEngine(generate) for key in "ab"}), 1
        )
    assert closed.is_set()


@pytest.mark.asyncio
async def test_concurrent_benchmark_propagates_external_cancellation() -> None:
    started = asyncio.Event()
    active = 0

    async def generate(request: GenerateRequest) -> GenerateResponse:
        nonlocal active
        active += 1
        if active == 2:
            started.set()
        try:
            await asyncio.Event().wait()
            raise AssertionError
        finally:
            active -= 1

    runner = BenchmarkRunner(policy=BenchmarkPolicy(max_concurrency=2))
    task = asyncio.create_task(
        runner.run(_dataset(), {key: EvaluationEngine(generate) for key in "abc"})
    )
    await asyncio.wait_for(started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert active == 0
