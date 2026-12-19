from collections.abc import Awaitable, Callable
from decimal import Decimal

import pytest
from pydantic import ValidationError

from lre.benchmarking import (
    BenchmarkComparison,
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
