from pydantic import BaseModel, ConfigDict, Field


class GuardrailPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    max_iterations: int = Field(default=10, gt=0)
    max_calls: int = Field(default=20, gt=0)
    max_tool_calls: int = Field(default=10, ge=0)
    max_output_tokens: int = Field(default=8192, gt=0)
    max_total_tokens: int = Field(default=100_000, gt=0)
    max_cost_usd: float | None = Field(default=None, gt=0)
    timeout_seconds: float = Field(default=30.0, gt=0)


class ToolDefinition(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    name: str = Field(min_length=1, pattern=r"^[A-Za-z0-9_-]+$")
    arguments_model: type[BaseModel]


class ToolCall(BaseModel):
    name: str = Field(min_length=1)
    arguments: dict[str, object]
