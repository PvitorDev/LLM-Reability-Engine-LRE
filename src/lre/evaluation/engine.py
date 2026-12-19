from collections.abc import Awaitable, Callable, Mapping
from datetime import UTC, datetime
from time import perf_counter
from typing import Protocol

from lre.core.models import GenerateRequest, GenerateResponse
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
        cost_ledger = CostLedger(CostSource(dataset.source.value))
        deterministic_results: list[DeterministicCaseResult] = []
        semantic_results: list[SemanticCaseResult] = []
        content: list[EvaluationContent] = []

        for case in dataset.cases:
            try:
                response = await self._generate(case.request)
            except Exception as exc:
                failure_type = type(exc).__name__
                deterministic_results.append(
                    DeterministicCaseResult(
                        case_id=case.case_id,
                        generation_error_type=failure_type,
                        skipped_assertions=len(case.assertions),
                    )
                )
                if self._semantic_evaluator is not None:
                    semantic_results.append(
                        SemanticCaseResult(
                            case_id=case.case_id,
                            evaluator=self._semantic_evaluator.name,
                            error_type=failure_type,
                        )
                    )
                if include_content:
                    content.append(
                        EvaluationContent(
                            case_id=case.case_id,
                            input_messages=tuple(case.request.messages),
                        )
                    )
                continue

            cost_ledger.record_usage(
                response.usage,
                provider=response.provider,
                model=response.model,
                profile=self._pricing_profiles.get((response.provider, response.model)),
            )
            deterministic_results.append(
                DeterministicCaseResult(
                    case_id=case.case_id,
                    assertions=tuple(
                        self._evaluate_assertion(
                            assertion.kind,
                            assertion.name,
                            assertion.expected,
                            response.content,
                        )
                        for assertion in case.assertions
                    ),
                )
            )
            if self._semantic_evaluator is not None:
                semantic_results.append(
                    await self._evaluate_semantic(case.case_id, case, response)
                )
            if include_content:
                content.append(
                    EvaluationContent(
                        case_id=case.case_id,
                        input_messages=tuple(case.request.messages),
                        response_content=response.content,
                    )
                )

        return EvaluationReport(
            dataset_id=dataset.dataset_id,
            source=dataset.source,
            started_at=started_at,
            completed_at=datetime.now(UTC),
            duration_seconds=perf_counter() - started_clock,
            deterministic_results=tuple(deterministic_results),
            semantic_results=tuple(semantic_results),
            content=tuple(content),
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
