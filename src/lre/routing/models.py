from pydantic import BaseModel, Field

from lre.core.models import TaskComplexity


class ModelProfile(BaseModel):
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    input_cost_per_million: float = Field(ge=0)
    output_cost_per_million: float = Field(ge=0)
    expected_latency_ms: float = Field(gt=0)
    complexity_tier: TaskComplexity = TaskComplexity.STANDARD
    capabilities: frozenset[str] = Field(default_factory=frozenset)
    enabled: bool = True
