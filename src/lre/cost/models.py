from __future__ import annotations

from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from lre.core.models import Usage


class CostSource(StrEnum):
    REAL = "real"
    SIMULATED = "simulated"


class UsageCostRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    source: CostSource
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    usage: Usage
    pricing_version: str | None = None
    input_cost_per_million: Decimal | None = Field(default=None, ge=0)
    output_cost_per_million: Decimal | None = Field(default=None, ge=0)
    input_cost_usd: Decimal | None = Field(default=None, ge=0)
    output_cost_usd: Decimal | None = Field(default=None, ge=0)
    estimated_cost_usd: Decimal | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_pricing_fields(self) -> UsageCostRecord:
        if self.pricing_version is None:
            if any(
                value is not None
                for value in (
                    self.input_cost_per_million,
                    self.output_cost_per_million,
                    self.input_cost_usd,
                    self.output_cost_usd,
                    self.estimated_cost_usd,
                )
            ):
                raise ValueError("costs require a configured pricing version")
            return self
        if self.input_cost_per_million is None or self.output_cost_per_million is None:
            raise ValueError("pricing version requires both configured rates")
        if (self.usage.input_tokens is None) != (self.input_cost_usd is None):
            raise ValueError("input cost availability must match input token availability")
        if (self.usage.output_tokens is None) != (self.output_cost_usd is None):
            raise ValueError("output cost availability must match output token availability")
        expected_total = (
            None
            if self.input_cost_usd is None or self.output_cost_usd is None
            else self.input_cost_usd + self.output_cost_usd
        )
        if self.estimated_cost_usd != expected_total:
            raise ValueError("estimated cost must equal input plus output cost")
        return self


class UsageCostReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    source: CostSource
    records: tuple[UsageCostRecord, ...]
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    pricing_versions: tuple[str, ...] = ()
    cost_estimation_complete: bool
    estimated_cost_usd: Decimal | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_source_and_total(self) -> UsageCostReport:
        if any(record.source is not self.source for record in self.records):
            raise ValueError("usage records must have the report source")
        expected_input_tokens = (
            sum(
                record.usage.input_tokens
                for record in self.records
                if record.usage.input_tokens is not None
            )
            if self.records
            and all(record.usage.input_tokens is not None for record in self.records)
            else None
        )
        expected_output_tokens = (
            sum(
                record.usage.output_tokens
                for record in self.records
                if record.usage.output_tokens is not None
            )
            if self.records
            and all(record.usage.output_tokens is not None for record in self.records)
            else None
        )
        if self.input_tokens != expected_input_tokens:
            raise ValueError("input token total must match reported usage")
        if self.output_tokens != expected_output_tokens:
            raise ValueError("output token total must match reported usage")

        expected_versions = tuple(
            sorted(
                {
                    record.pricing_version
                    for record in self.records
                    if record.pricing_version is not None
                }
            )
        )
        if self.pricing_versions != expected_versions:
            raise ValueError("pricing versions must match the recorded usage")

        expected_complete = bool(self.records) and all(
            record.estimated_cost_usd is not None for record in self.records
        )
        if self.cost_estimation_complete != expected_complete:
            raise ValueError("cost estimation completeness must match the recorded usage")
        if expected_complete:
            if not self.records or any(
                record.estimated_cost_usd is None for record in self.records
            ):
                raise ValueError("complete cost estimation requires priced usage records")
            expected = sum(
                (
                    record.estimated_cost_usd
                    for record in self.records
                    if record.estimated_cost_usd is not None
                ),
                start=Decimal(0),
            )
            if self.estimated_cost_usd != expected:
                raise ValueError("report cost must equal the sum of record costs")
        elif self.estimated_cost_usd is not None:
            raise ValueError("incomplete pricing must not report a total cost")
        return self
