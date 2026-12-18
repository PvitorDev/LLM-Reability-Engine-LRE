from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from lre.evaluation.models import EvaluationReport, EvaluationSource


class DeterministicSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    case_count: int = Field(ge=0)
    generation_failures: int = Field(ge=0)
    assertions_passed: int = Field(ge=0)
    assertions_total: int = Field(ge=0)
    assertion_pass_rate: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_summary(self) -> DeterministicSummary:
        if self.assertions_passed > self.assertions_total:
            raise ValueError("assertions_passed cannot exceed assertions_total")
        expected_rate = (
            self.assertions_passed / self.assertions_total
            if self.assertions_total
            else None
        )
        if self.assertion_pass_rate != expected_rate:
            raise ValueError("assertion pass rate must match deterministic results")
        if self.generation_failures > self.case_count:
            raise ValueError("generation failures cannot exceed case count")
        return self


class BenchmarkRun(BaseModel):
    model_config = ConfigDict(frozen=True)

    configuration_id: str = Field(min_length=1)
    report: EvaluationReport
    deterministic: DeterministicSummary

    @model_validator(mode="after")
    def validate_deterministic_summary(self) -> BenchmarkRun:
        case_results = self.report.deterministic_results
        assertions = tuple(
            assertion
            for case_result in case_results
            for assertion in case_result.assertions
        )
        passed = sum(assertion.passed for assertion in assertions)
        total = len(assertions)
        expected = DeterministicSummary(
            case_count=len(case_results),
            generation_failures=sum(
                result.generation_error_type is not None for result in case_results
            ),
            assertions_passed=passed,
            assertions_total=total,
            assertion_pass_rate=passed / total if total else None,
        )
        if self.deterministic != expected:
            raise ValueError("deterministic summary must match the evaluation report")
        return self


class BenchmarkComparison(BaseModel):
    model_config = ConfigDict(frozen=True)

    dataset_id: str = Field(min_length=1)
    source: EvaluationSource
    runs: tuple[BenchmarkRun, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_runs(self) -> BenchmarkComparison:
        configuration_ids = [run.configuration_id for run in self.runs]
        if len(configuration_ids) != len(set(configuration_ids)):
            raise ValueError("configuration_id values must be unique")
        if any(run.report.dataset_id != self.dataset_id for run in self.runs):
            raise ValueError("all benchmark runs must use the same dataset")
        if any(run.report.source is not self.source for run in self.runs):
            raise ValueError("all benchmark runs must use the same source")
        return self
