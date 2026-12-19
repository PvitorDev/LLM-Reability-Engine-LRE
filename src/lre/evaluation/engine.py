import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from time import perf_counter
from typing import Protocol

from lre.core.models import GenerateRequest, GenerateResponse, Usage
from lre.cost import CostLedger, CostSource
from lre.evaluation.models import (
    AssertionKind,
    AssertionResult,
    DeterministicCaseResult,
    EvaluationCase,
    EvaluationContent,
    EvaluationDataset,
    EvaluationReport,
    SemanticCaseResult,
)
from lre.routing.models import ModelProfile

Generate = Callable[[GenerateRequest], Awaitable[GenerateResponse]]


class SemanticEvaluator(Protocol):
    @property
    def name(self) -> str: ...

    async def evaluate(
        self,
        case: EvaluationCase,
        response: GenerateResponse,
    ) -> float: ...


@dataclass(frozen=True)
class CaseOutcome:
    deterministic: DeterministicCaseResult
    semantic: SemanticCaseResult | None
    content: EvaluationContent | None
    usage: tuple[str, str, Usage] | None

    @property
    def error(self) -> str | None:
        return self.deterministic.generation_error_type or (
            self.semantic.error_type if self.semantic else None
        )


class EvaluationEngine:
    def __init__(
        self,
        generate: Generate,
        *,
        semantic_evaluator: SemanticEvaluator | None = None,
        pricing_profiles: Mapping[tuple[str, str], ModelProfile] | None = None,
    ) -> None:
        self._generate = generate
        self._semantic_evaluator = semantic_evaluator
        self._pricing_profiles = dict(pricing_profiles or {})
        for key, profile in tuple(self._pricing_profiles.items()):
            if key != (profile.provider, profile.model):
                raise ValueError("pricing profile keys must match provider/model values")
            for alias in profile.response_aliases:
                other = self._pricing_profiles.setdefault((profile.provider, alias), profile)
                if other != profile:
                    raise ValueError("Ambiguous pricing profile alias")

    async def evaluate(
        self,
        dataset: EvaluationDataset,
        *,
        include_content: bool = False,
    ) -> EvaluationReport:
        started_at = datetime.now(UTC)
        started_clock = perf_counter()
        outcomes = [
            await self.evaluate_case(case, include_content=include_content)
            for case in dataset.cases
        ]
        return self.build_report(dataset, outcomes, started_at, started_clock)

    async def evaluate_case(
        self,
        case: EvaluationCase,
        *,
        include_content: bool = False,
        timeout_seconds: float | None = None,
        skip_error: str | None = None,
    ) -> CaseOutcome:
        error = skip_error
        response = None
        semantic = None
        evaluator = self._semantic_evaluator
        if error is None:
            try:
                async with asyncio.timeout(timeout_seconds):
                    response = await self._generate(case.request)
                    if evaluator is not None:
                        semantic = await self._evaluate_semantic(case.case_id, case, response)
            except Exception as exc:
                error = type(exc).__name__
        if error and evaluator is not None:
            semantic = SemanticCaseResult(
                case_id=case.case_id, evaluator=evaluator.name, error_type=error
            )
        if response is None:
            result = DeterministicCaseResult(
                case_id=case.case_id,
                generation_error_type=error,
                skipped_assertions=len(case.assertions),
            )
        else:
            result = DeterministicCaseResult(
                case_id=case.case_id,
                assertions=tuple(
                    self._evaluate_assertion(item.kind, item.name, item.expected, response.content)
                    for item in case.assertions
                ),
            )
        content = None
        if include_content:
            content = EvaluationContent(
                case_id=case.case_id,
                input_messages=tuple(case.request.messages),
                response_content=response.content if response else None,
            )
        return CaseOutcome(
            result,
            semantic,
            content,
            (response.provider, response.model, response.usage) if response else None,
        )

    def build_report(
        self,
        dataset: EvaluationDataset,
        outcomes: list[CaseOutcome],
        started_at: datetime,
        started_clock: float,
    ) -> EvaluationReport:
        cost_ledger = CostLedger(CostSource(dataset.source.value))
        for outcome in outcomes:
            if outcome.usage is not None:
                provider, model, usage = outcome.usage
                cost_ledger.record_usage(
                    usage,
                    provider=provider,
                    model=model,
                    profile=self._pricing_profiles.get((provider, model)),
                )

        return EvaluationReport(
            dataset_id=dataset.dataset_id,
            source=dataset.source,
            started_at=started_at,
            completed_at=datetime.now(UTC),
            duration_seconds=perf_counter() - started_clock,
            deterministic_results=tuple(o.deterministic for o in outcomes),
            semantic_results=tuple(o.semantic for o in outcomes if o.semantic is not None),
            content=tuple(o.content for o in outcomes if o.content is not None),
            usage_cost=cost_ledger.report(),
        )

    @staticmethod
    def _evaluate_assertion(
        kind: AssertionKind,
        name: str,
        expected: str,
        actual: str,
    ) -> AssertionResult:
        if kind is AssertionKind.EXACT_MATCH:
            passed = actual == expected
        else:
            passed = expected in actual
        return AssertionResult(name=name, kind=kind, passed=passed)

    async def _evaluate_semantic(
        self,
        case_id: str,
        case: EvaluationCase,
        response: GenerateResponse,
    ) -> SemanticCaseResult:
        evaluator = self._semantic_evaluator
        if evaluator is None:
            raise RuntimeError("Semantic evaluator is not configured")
        try:
            score = await evaluator.evaluate(case, response)
            return SemanticCaseResult(
                case_id=case_id,
                evaluator=evaluator.name,
                score=score,
            )
        except Exception as exc:
            return SemanticCaseResult(
                case_id=case_id,
                evaluator=evaluator.name,
                error_type=type(exc).__name__,
            )
