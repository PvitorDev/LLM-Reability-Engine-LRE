from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from decimal import Decimal

import pytest
from pydantic import ValidationError

from lre.core.models import (
    ExecutionStatus,
    GenerateRequest,
    GenerateResponse,
    Message,
    MessageRole,
    Usage,
)
from lre.cost import CostSource, UsageCostReport
from lre.evaluation import (
    AssertionKind,
    DeterministicAssertion,
    EvaluationCase,
    EvaluationDataset,
    EvaluationEngine,
    EvaluationReport,
    EvaluationSource,
)
from lre.routing import ModelProfile

Generate = Callable[[GenerateRequest], Awaitable[GenerateResponse]]


def _request(content: str) -> GenerateRequest:
    return GenerateRequest(messages=[Message(role=MessageRole.USER, content=content)])


def _response(
    content: str,
    *,
    usage: Usage | None = None,
) -> GenerateResponse:
    return GenerateResponse(
        content=content,
        provider="test",
        model="test-model",
        status=ExecutionStatus.COMPLETED,
        usage=usage if usage is not None else Usage(),
    )


def _dataset(
    *,
    source: EvaluationSource = EvaluationSource.REAL,
) -> EvaluationDataset:
    return EvaluationDataset(
        dataset_id="basic",
        source=source,
        cases=(
            EvaluationCase(
                case_id="case-1",
                request=_request("private prompt"),
                assertions=(
                    DeterministicAssertion(
                        name="exact",
                        kind=AssertionKind.EXACT_MATCH,
                        expected="expected output",
                    ),
                    DeterministicAssertion(
                        name="contains",
                        kind=AssertionKind.CONTAINS,
                        expected="expected",
                    ),
                ),
                semantic_reference="private reference",
            ),
        ),
    )


@pytest.mark.asyncio
async def test_evaluation_reports_deterministic_assertions_without_content() -> None:
    async def generate(request: GenerateRequest) -> GenerateResponse:
        return _response("expected output")

    report = await EvaluationEngine(generate).evaluate(_dataset())

    assert report.source is EvaluationSource.REAL
    assert [result.passed for result in report.deterministic_results[0].assertions] == [
        True,
        True,
    ]
    assert report.semantic_results == ()
    assert report.content == ()
    assert report.usage_cost.input_tokens is None
    assert report.usage_cost.estimated_cost_usd is None


@pytest.mark.asyncio
async def test_evaluation_tracks_real_usage_with_versioned_pricing() -> None:
    async def generate(request: GenerateRequest) -> GenerateResponse:
        return _response(
            "expected output",
            usage=Usage(input_tokens=10, output_tokens=20),
        )

    profile = ModelProfile(
        provider="test",
        model="test-model",
        pricing_version="pricing-2026-01",
        input_cost_per_million=2,
        output_cost_per_million=3,
        expected_latency_ms=100,
    )
    report = await EvaluationEngine(
        generate,
        pricing_profiles={("test", "test-model"): profile},
    ).evaluate(_dataset())

    assert report.usage_cost.input_tokens == 10
    assert report.usage_cost.output_tokens == 20
    assert report.usage_cost.pricing_versions == ("pricing-2026-01",)
    assert report.usage_cost.estimated_cost_usd == Decimal("0.00008")


@pytest.mark.asyncio
async def test_semantic_results_are_injected_labeled_and_separate() -> None:
    class FakeSemanticEvaluator:
        name = "injected-evaluator"
        calls = 0

        async def evaluate(
            self,
            case: EvaluationCase,
            response: GenerateResponse,
        ) -> float:
            self.calls += 1
            assert case.semantic_reference == "private reference"
            assert response.content == "expected output"
            return 0.75

    async def generate(request: GenerateRequest) -> GenerateResponse:
        return _response("expected output")

    evaluator = FakeSemanticEvaluator()
    report = await EvaluationEngine(
        generate,
        semantic_evaluator=evaluator,
    ).evaluate(_dataset())

    assert evaluator.calls == 1
    assert len(report.deterministic_results) == 1
    assert report.deterministic_results[0].assertions[0].passed
    assert len(report.semantic_results) == 1
    assert report.semantic_results[0].score == 0.75
    assert report.semantic_results[0].deterministic is False


@pytest.mark.asyncio
async def test_evaluation_content_requires_explicit_opt_in() -> None:
    async def generate(request: GenerateRequest) -> GenerateResponse:
        return _response("private response")

    report = await EvaluationEngine(generate).evaluate(
        _dataset(source=EvaluationSource.SIMULATED),
        include_content=True,
    )

    assert report.source is EvaluationSource.SIMULATED
    assert report.content[0].input_messages[0].content == "private prompt"
    assert report.content[0].response_content == "private response"


@pytest.mark.asyncio
async def test_generation_failure_is_reported_without_exception_message() -> None:
    async def generate(request: GenerateRequest) -> GenerateResponse:
        raise RuntimeError("secret prompt text must not appear")

    report = await EvaluationEngine(generate).evaluate(
        _dataset(),
        include_content=True,
    )

    assert report.deterministic_results[0].generation_error_type == "RuntimeError"
    assert report.deterministic_results[0].assertions == ()
    assert report.content[0].response_content is None
    assert "secret prompt text" not in repr(report)


def test_dataset_requires_explicit_source_and_unique_case_ids() -> None:
    case = EvaluationCase(case_id="same", request=_request("input"))

    with pytest.raises(ValidationError):
        EvaluationDataset(dataset_id="missing-source", cases=(case,))

    with pytest.raises(ValidationError, match="unique"):
        EvaluationDataset(
            dataset_id="duplicate-cases",
            source=EvaluationSource.REAL,
            cases=(case, case),
        )


def test_semantic_result_requires_valid_score_or_error() -> None:
    from lre.evaluation import SemanticCaseResult

    with pytest.raises(ValidationError):
        SemanticCaseResult(case_id="case-1", evaluator="judge")
    with pytest.raises(ValidationError):
        SemanticCaseResult(
            case_id="case-1",
            evaluator="judge",
            score=1.5,
        )


def test_evaluation_report_rejects_mixed_usage_source() -> None:
    now = datetime.now(UTC)
    with pytest.raises(ValidationError, match="same source"):
        EvaluationReport(
            dataset_id="basic",
            source=EvaluationSource.REAL,
            started_at=now,
            completed_at=now,
            duration_seconds=0,
            deterministic_results=(),
            usage_cost=UsageCostReport(
                source=CostSource.SIMULATED,
                records=(),
                input_tokens=None,
                output_tokens=None,
                cost_estimation_complete=False,
            ),
        )


async def test_evaluation_prices_declared_response_alias() -> None:
    profile = ModelProfile(
        provider="test",
        model="latest",
        response_aliases={"test-model"},
        pricing_version="v1",
        input_cost_per_million=1,
        output_cost_per_million=1,
        expected_latency_ms=1,
    )

    async def generate(request: GenerateRequest) -> GenerateResponse:
        return _response("expected output", usage=Usage(input_tokens=1, output_tokens=1))

    engine = EvaluationEngine(generate, pricing_profiles={("test", "latest"): profile})
    report = await engine.evaluate(_dataset())
    assert report.usage_cost.cost_estimation_complete
