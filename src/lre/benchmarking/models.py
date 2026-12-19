from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

from lre.evaluation.models import EvaluationReport, EvaluationSource


class BenchmarkPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, allow_inf_nan=False, extra="forbid")

    max_concurrency: int = Field(default=1, gt=0)
    timeout_seconds: float | None = Field(default=None, gt=0)
    max_cost_usd: float | None = Field(default=None, gt=0)
    fail_fast: bool = False


class DeterministicSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    case_count: int = Field(ge=0)
    generation_failures: int = Field(ge=0)
    assertions_passed: int = Field(ge=0)
    assertions_total: int = Field(ge=0)
    assertion_pass_rate: float | None = Field(default=None, ge=0.0, le=1.0)

    assertions_expected: int | None = Field(default=None, ge=0)
    successful_cases: int | None = Field(default=None, ge=0)

    @computed_field
    def successful_generations(self) -> int:
        return self.case_count - self.generation_failures

    @computed_field
    def generation_success_rate(self) -> float | None:
        return (
            (self.case_count - self.generation_failures) / self.case_count
            if self.case_count
            else None
        )

    @computed_field
    def overall_success_rate(self) -> float | None:
        if self.successful_cases is None or not self.case_count:
            return None
        return self.successful_cases / self.case_count

    @computed_field
    def assertion_coverage(self) -> float | None:
        return (
            self.assertions_total / self.assertions_expected if self.assertions_expected else None
        )

    @classmethod
    def from_report(cls, report: EvaluationReport) -> DeterministicSummary:
        results = report.deterministic_results
        total = sum(len(r.assertions) for r in results)
        passed = sum(a.passed for r in results for a in r.assertions)
        return cls(
            case_count=len(results),
            generation_failures=sum(r.generation_error_type is not None for r in results),
            assertions_passed=passed,
            assertions_total=total,
            assertion_pass_rate=passed / total if total else None,
            assertions_expected=total + sum(r.skipped_assertions for r in results),
            successful_cases=sum(
                r.generation_error_type is None
                and not r.skipped_assertions
                and all(a.passed for a in r.assertions)
                for r in results
            ),
        )

    @model_validator(mode="after")
    def validate_summary(self) -> DeterministicSummary:
        if (
            self.successful_cases is not None
            and self.successful_cases > self.case_count - self.generation_failures
        ):
            raise ValueError("Successful cases exceed successful generations")
        if (
            self.assertions_expected is not None
            and self.assertions_total > self.assertions_expected
        ):
            raise ValueError("Executed assertions exceed expected assertions")
        if self.assertions_passed > self.assertions_total:
            raise ValueError("assertions_passed cannot exceed assertions_total")
        expected_rate = (
            self.assertions_passed / self.assertions_total if self.assertions_total else None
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
        expected = DeterministicSummary.from_report(self.report)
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
