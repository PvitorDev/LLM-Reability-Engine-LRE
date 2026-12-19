from pydantic import BaseModel, ConfigDict, Field

from lre.core.models import TaskComplexity


class ModelProfile(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, frozen=True)

    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    pricing_version: str = Field(min_length=1)
    input_cost_per_million: float = Field(ge=0)
    output_cost_per_million: float = Field(ge=0)
    expected_latency_ms: float = Field(gt=0)
    complexity_tier: TaskComplexity = TaskComplexity.STANDARD
    capabilities: frozenset[str] = Field(default_factory=frozenset)
    enabled: bool = True
    response_aliases: frozenset[str] = Field(default_factory=frozenset)

    def matches_response(self, provider: str, model: str) -> bool:
        return provider == self.provider and (model == self.model or model in self.response_aliases)
