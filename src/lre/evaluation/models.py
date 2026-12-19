from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from lre.core.models import GenerateRequest, Message
from lre.cost.models import UsageCostReport


class EvaluationSource(StrEnum):
    REAL = "real"
    SIMULATED = "simulated"


class AssertionKind(StrEnum):
    EXACT_MATCH = "exact_match"
    CONTAINS = "contains"


class DeterministicAssertion(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1)
    kind: AssertionKind
    expected: str = Field(min_length=1)


class EvaluationCase(BaseModel):
    model_config = ConfigDict(frozen=True)

    case_id: str = Field(min_length=1)
    request: GenerateRequest
    assertions: tuple[DeterministicAssertion, ...] = ()
    semantic_reference: str | None = None


class EvaluationDataset(BaseModel):
    model_config = ConfigDict(frozen=True)

    dataset_id: str = Field(min_length=1)
    source: EvaluationSource
    cases: tuple[EvaluationCase, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_unique_case_ids(self) -> EvaluationDataset:
        case_ids = [case.case_id for case in self.cases]
        if len(case_ids) != len(set(case_ids)):
            raise ValueError("case_id values must be unique within a dataset")
        return self


class AssertionResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    kind: AssertionKind
    passed: bool


class DeterministicCaseResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    case_id: str
    assertions: tuple[AssertionResult, ...] = ()
    generation_error_type: str | None = None
    skipped_assertions: int = Field(default=0, ge=0)


class SemanticCaseResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    case_id: str
    evaluator: str = Field(min_length=1)
    score: float | None = Field(default=None, ge=0.0, le=1.0)
    error_type: str | None = None
    deterministic: Literal[False] = False

    @model_validator(mode="after")
    def validate_outcome(self) -> SemanticCaseResult:
        if (self.score is None) == (self.error_type is None):
            raise ValueError("exactly one of score or error_type must be provided")
        return self


class EvaluationContent(BaseModel):
    model_config = ConfigDict(frozen=True)

    case_id: str
    input_messages: tuple[Message, ...]
    response_content: str | None = None


class EvaluationReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    dataset_id: str
    source: EvaluationSource
    started_at: datetime
    completed_at: datetime
    duration_seconds: float = Field(ge=0)
    deterministic_results: tuple[DeterministicCaseResult, ...]
    semantic_results: tuple[SemanticCaseResult, ...] = ()
    content: tuple[EvaluationContent, ...] = ()
    usage_cost: UsageCostReport

    @model_validator(mode="after")
    def validate_report_integrity(self) -> EvaluationReport:
        if self.usage_cost.source.value != self.source.value:
            raise ValueError("evaluation and usage reports must have the same source")
        if self.completed_at < self.started_at:
            raise ValueError("completed_at cannot precede started_at")
        case_ids = [result.case_id for result in self.deterministic_results]
        if len(case_ids) != len(set(case_ids)):
            raise ValueError("deterministic case results must have unique case IDs")
        known_case_ids = set(case_ids)
        semantic_case_ids = [result.case_id for result in self.semantic_results]
        if any(case_id not in known_case_ids for case_id in semantic_case_ids):
            raise ValueError("semantic results must reference a deterministic case result")
        if len(semantic_case_ids) != len(set(semantic_case_ids)):
            raise ValueError("semantic case results must have unique case IDs")
        content_case_ids = [item.case_id for item in self.content]
        if any(case_id not in known_case_ids for case_id in content_case_ids):
            raise ValueError("content must reference a deterministic case result")
        if len(content_case_ids) != len(set(content_case_ids)):
            raise ValueError("content case IDs must be unique")
        return self
