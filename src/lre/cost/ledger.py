from decimal import Decimal

from lre.core.models import Usage
from lre.cost.calculator import calculate_usage_cost
from lre.cost.models import CostSource, UsageCostRecord, UsageCostReport
from lre.routing.models import ModelProfile


class CostLedger:
    def __init__(self, source: CostSource) -> None:
        self._source = source
        self._records: list[UsageCostRecord] = []

    def record_usage(
        self,
        usage: Usage,
        *,
        provider: str,
        model: str,
        profile: ModelProfile | None = None,
    ) -> UsageCostRecord:
        if profile is not None and (profile.provider, profile.model) != (provider, model):
            raise ValueError("pricing profile must match the reported provider and model")

        pricing_version: str | None = None
        input_rate: Decimal | None = None
        output_rate: Decimal | None = None
        input_cost: Decimal | None = None
        output_cost: Decimal | None = None
        estimated_cost: Decimal | None = None
        if profile is not None:
            pricing_version = profile.pricing_version
            input_rate = Decimal(str(profile.input_cost_per_million))
            output_rate = Decimal(str(profile.output_cost_per_million))
            input_cost, output_cost = calculate_usage_cost(usage, profile)
            if input_cost is not None and output_cost is not None:
                estimated_cost = input_cost + output_cost

        record = UsageCostRecord(
            source=self._source,
            provider=provider,
            model=model,
            usage=usage,
            pricing_version=pricing_version,
            input_cost_per_million=input_rate,
            output_cost_per_million=output_rate,
            input_cost_usd=input_cost,
            output_cost_usd=output_cost,
            estimated_cost_usd=estimated_cost,
        )
        self._records.append(record)
        return record

    def report(self) -> UsageCostReport:
        records = tuple(self._records)
        cost_estimation_complete = bool(records) and all(
            record.estimated_cost_usd is not None for record in records
        )
        estimated_cost = (
            sum(
                (
                    record.estimated_cost_usd
                    for record in records
                    if record.estimated_cost_usd is not None
                ),
                start=Decimal(0),
            )
            if cost_estimation_complete
            else None
        )
        pricing_versions = tuple(
            sorted(
                {
                    record.pricing_version
                    for record in records
                    if record.pricing_version is not None
                }
            )
        )
        return UsageCostReport(
            source=self._source,
            records=records,
            input_tokens=(
                sum(
                    record.usage.input_tokens
                    for record in records
                    if record.usage.input_tokens is not None
                )
                if records and all(record.usage.input_tokens is not None for record in records)
                else None
            ),
            output_tokens=(
                sum(
                    record.usage.output_tokens
                    for record in records
                    if record.usage.output_tokens is not None
                )
                if records and all(record.usage.output_tokens is not None for record in records)
                else None
            ),
            pricing_versions=pricing_versions,
            cost_estimation_complete=cost_estimation_complete,
            estimated_cost_usd=estimated_cost,
        )
