from decimal import Decimal

import pytest
from pydantic import ValidationError

from lre.core.models import Usage
from lre.cost import CostLedger, CostSource, UsageCostRecord, UsageCostReport
from lre.routing import ModelProfile


def _profile() -> ModelProfile:
    return ModelProfile(
        provider="provider-a",
        model="model-a",
        pricing_version="2026-01",
        input_cost_per_million=2.5,
        output_cost_per_million=5,
        expected_latency_ms=100,
    )


def test_cost_ledger_records_actual_usage_and_pricing_version() -> None:
    ledger = CostLedger(CostSource.REAL)
    ledger.record_usage(
        Usage(input_tokens=500, output_tokens=200),
        provider="provider-a",
        model="model-a",
        profile=_profile(),
    )

    report = ledger.report()

    assert report.source is CostSource.REAL
    assert report.input_tokens == 500
    assert report.output_tokens == 200
    assert report.pricing_versions == ("2026-01",)
    assert report.cost_estimation_complete
    assert report.estimated_cost_usd == Decimal("0.00225")
    assert report.records[0].input_cost_usd == Decimal("0.00125")
    assert report.records[0].output_cost_usd == Decimal("0.001")


def test_missing_usage_remains_unknown_instead_of_becoming_zero() -> None:
    ledger = CostLedger(CostSource.SIMULATED)
    ledger.record_usage(
        Usage(),
        provider="provider-a",
        model="model-a",
        profile=_profile(),
    )

    report = ledger.report()

    assert report.source is CostSource.SIMULATED
    assert report.input_tokens is None
    assert report.output_tokens is None
    assert report.estimated_cost_usd is None
    assert not report.cost_estimation_complete
    assert report.records[0].pricing_version == "2026-01"
    assert report.records[0].input_cost_usd is None


def test_partial_usage_reports_only_known_component_cost() -> None:
    ledger = CostLedger(CostSource.REAL)
    ledger.record_usage(
        Usage(input_tokens=400),
        provider="provider-a",
        model="model-a",
        profile=_profile(),
    )

    report = ledger.report()
    record = report.records[0]

    assert report.input_tokens == 400
    assert report.output_tokens is None
    assert report.estimated_cost_usd is None
    assert record.input_cost_usd == Decimal("0.001")
    assert record.output_cost_usd is None


def test_pricing_profile_must_match_reported_model() -> None:
    ledger = CostLedger(CostSource.REAL)

    with pytest.raises(ValueError, match="must match"):
        ledger.record_usage(
            Usage(input_tokens=1, output_tokens=1),
            provider="other",
            model="model-a",
            profile=_profile(),
        )


def test_model_profile_requires_a_pricing_version() -> None:
    with pytest.raises(ValidationError):
        ModelProfile(
            provider="provider-a",
            model="model-a",
            input_cost_per_million=1,
            output_cost_per_million=1,
            expected_latency_ms=100,
        )


def test_cost_report_rejects_mixed_real_and_simulated_usage() -> None:
    record = UsageCostRecord(
        source=CostSource.SIMULATED,
        provider="provider-a",
        model="model-a",
        usage=Usage(input_tokens=1, output_tokens=1),
    )

    with pytest.raises(ValidationError, match="report source"):
        UsageCostReport(
            source=CostSource.REAL,
            records=(record,),
            input_tokens=1,
            output_tokens=1,
            cost_estimation_complete=False,
        )
