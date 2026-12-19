import asyncio
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from decimal import Decimal
from time import perf_counter

from lre.benchmarking.models import (
    BenchmarkComparison,
    BenchmarkPolicy,
    BenchmarkRun,
    DeterministicSummary,
)
from lre.evaluation import EvaluationCase, EvaluationDataset, EvaluationEngine, EvaluationReport
from lre.evaluation.engine import CaseOutcome


class BenchmarkRunner:
    def __init__(
        self,
        *,
        policy: BenchmarkPolicy | None = None,
        estimate_cost: Callable[[str, EvaluationCase], Decimal] | None = None,
    ) -> None:
        self.policy = policy or BenchmarkPolicy()
        self.estimate_cost = estimate_cost

    async def run(
        self,
        dataset: EvaluationDataset,
        configurations: Mapping[str, EvaluationEngine],
        *,
        include_content: bool = False,
    ) -> BenchmarkComparison:
        if not configurations:
            raise ValueError("At least one benchmark configuration is required")

        policy = self.policy
        remaining = Decimal(str(policy.max_cost_usd)) if policy.max_cost_usd is not None else None
        estimate = self.estimate_cost
        ids = sorted(configurations)
        jobs = ((key, case) for key in ids for case in dataset.cases)
        outcomes: dict[str, dict[str, CaseOutcome]] = {key: {} for key in ids}
        starts: dict[str, tuple[datetime, float]] = {}
        reports: dict[str, EvaluationReport] = {}

        async def worker() -> None:
            nonlocal remaining
            for key, case in jobs:
                engine = configurations[key]
                if key not in starts:
                    starts[key] = datetime.now(UTC), perf_counter()
                error = None
                if remaining is not None:
                    if estimate is None:
                        raise ValueError("Budget requires estimate_cost")
                    amount = estimate(key, case)
                    if not amount.is_finite() or amount < 0:
                        raise ValueError("Invalid case cost estimate")
                    if amount > remaining:
                        error = "BenchmarkBudgetExceeded"
                    else:
                        remaining -= amount
                outcome = await engine.evaluate_case(
                    case,
                    include_content=include_content,
                    timeout_seconds=policy.timeout_seconds,
                    skip_error=error,
                )
                if policy.fail_fast and outcome.error:
                    raise RuntimeError(f"{key}/{case.case_id}: {outcome.error}")
                results = outcomes[key]
                results[case.case_id] = outcome
                if len(results) == len(dataset.cases):
                    reports[key] = engine.build_report(
                        dataset, [results[c.case_id] for c in dataset.cases], *starts[key]
                    )
                    results.clear()

        size = min(policy.max_concurrency, len(ids) * len(dataset.cases))
        tasks = [asyncio.create_task(worker()) for _ in range(size)]
        try:
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

        runs: list[BenchmarkRun] = []
        for configuration_id in ids:
            report = reports[configuration_id]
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
