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
            deterministic = DeterministicSummary.from_report(report)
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
