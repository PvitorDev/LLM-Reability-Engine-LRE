import argparse
import asyncio
import json
from pathlib import Path

from lre.benchmarking import BenchmarkRunner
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

_PROVIDER = "simulated"
_MODEL = "simulated-demo"


class SimulatedGenerator:
    def __init__(self) -> None:
        self.calls = 0

    async def __call__(self, request: GenerateRequest) -> GenerateResponse:
        self.calls += 1
        return GenerateResponse(
            content="simulated demo response",
            provider=_PROVIDER,
            model=_MODEL,
            status=ExecutionStatus.COMPLETED,
            usage=Usage(input_tokens=12, output_tokens=4),
        )


def _load_pricing_profile(path: Path | None) -> ModelProfile | None:
    if path is None:
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    profile = ModelProfile.model_validate(data)
    if (profile.provider, profile.model) != (_PROVIDER, _MODEL):
        raise ValueError("pricing profile must target the simulated demo model")
    return profile


async def _run(profile: ModelProfile | None) -> dict[str, object]:
    dataset = EvaluationDataset(
        dataset_id="phase5-simulated-demo",
        source=EvaluationSource.SIMULATED,
        cases=(
            EvaluationCase(
                case_id="demo-1",
                request=GenerateRequest(
                    provider=_PROVIDER,
                    model=_MODEL,
                    messages=[
                        Message(
                            role=MessageRole.USER,
                            content="Return a simulated demo response.",
                        )
                    ],
                ),
                assertions=(
                    DeterministicAssertion(
                        name="contains-demo",
                        kind=AssertionKind.CONTAINS,
                        expected="simulated demo response",
                    ),
                ),
            ),
        ),
    )

    generators: dict[str, SimulatedGenerator] = {}
    configurations: dict[str, EvaluationEngine] = {}
    for configuration_id in ("baseline", "optimized", "reliability"):
        generator = SimulatedGenerator()
        generators[configuration_id] = generator
        configurations[configuration_id] = EvaluationEngine(
            generator,
            pricing_profiles=(
                {(_PROVIDER, _MODEL): profile} if profile is not None else None
            ),
        )

    comparison = await BenchmarkRunner().run(dataset, configurations)
    return {
        "source": comparison.source.value,
        "measurement_scope": (
            "Local fake adapter only; duration is harness runtime, not provider latency."
        ),
        "configurations": [
            {
                "configuration_id": run.configuration_id,
                "provider_calls": generators[run.configuration_id].calls,
                "duration_seconds": run.report.duration_seconds,
                "input_tokens": run.report.usage_cost.input_tokens,
                "output_tokens": run.report.usage_cost.output_tokens,
                "estimated_cost_usd": (
                    str(run.report.usage_cost.estimated_cost_usd)
                    if run.report.usage_cost.estimated_cost_usd is not None
                    else None
                ),
                "pricing_versions": list(run.report.usage_cost.pricing_versions),
                "successful_generations": run.deterministic.successful_generations,
                "generation_success_rate": run.deterministic.generation_success_rate,
                "overall_success_rate": run.deterministic.overall_success_rate,
                "assertion_coverage": run.deterministic.assertion_coverage,
                "assertions_expected": run.deterministic.assertions_expected,
                "assertion_pass_rate": run.deterministic.assertion_pass_rate,
            }
            for run in comparison.runs
        ],
        "not_measured": [
            "real provider latency or performance",
            "loop detection",
            "context preservation",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run a clearly labeled local simulated benchmark."
    )
    parser.add_argument(
        "--pricing-profile",
        type=Path,
        help="Optional JSON ModelProfile with externally configured, versioned prices.",
    )
    args = parser.parse_args(argv)
    result = asyncio.run(_run(_load_pricing_profile(args.pricing_profile)))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
