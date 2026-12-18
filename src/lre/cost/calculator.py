from decimal import Decimal

from lre.core.models import Usage
from lre.routing.models import ModelProfile

_TOKENS_PER_MILLION = Decimal(1_000_000)


def calculate_usage_cost(
    usage: Usage,
    profile: ModelProfile,
) -> tuple[Decimal | None, Decimal | None]:
    input_cost = (
        None
        if usage.input_tokens is None
        else Decimal(str(profile.input_cost_per_million))
        * usage.input_tokens
        / _TOKENS_PER_MILLION
    )
    output_cost = (
        None
        if usage.output_tokens is None
        else Decimal(str(profile.output_cost_per_million))
        * usage.output_tokens
        / _TOKENS_PER_MILLION
    )
    return input_cost, output_cost
