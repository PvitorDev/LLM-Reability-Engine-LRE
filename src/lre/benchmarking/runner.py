from collections.abc import Mapping

from lre.benchmarking.models import (
    BenchmarkComparison,
    BenchmarkRun,
    DeterministicSummary,
)
from lre.evaluation import EvaluationDataset, EvaluationEngine


class BenchmarkRunner:
    async def run(
        self,
        dataset: EvaluationDataset,
        configurations: Mapping[str, EvaluationEngine],
        *,
        include_content: bool = False,
    ) -> BenchmarkComparison:
        if not configurations:
            raise ValueError("At least one benchmark configuration is required")

        runs: list[BenchmarkRun] = []
        for configuration_id in sorted(configurations):
            report = await configurations[configuration_id].evaluate(
                dataset,
                include_content=include_content,
            )
            deterministic_results = report.deterministic_results
            assertion_results = tuple(
                assertion
                for case_result in deterministic_results
                for assertion in case_result.assertions
            )
            passed = sum(assertion.passed for assertion in assertion_results)
            total = len(assertion_results)
            deterministic = DeterministicSummary(
                case_count=len(deterministic_results),
                generation_failures=sum(
                    case_result.generation_error_type is not None
                    for case_result in deterministic_results
                ),
                assertions_passed=passed,
                assertions_total=total,
                assertion_pass_rate=passed / total if total else None,
            )
            runs.append(
                BenchmarkRun(
                    configuration_id=configuration_id,
                    report=report,
                    deterministic=deterministic,
                )
            )

        return BenchmarkComparison(
            dataset_id=dataset.dataset_id,
            source=dataset.source,
            runs=tuple(runs),
        )
