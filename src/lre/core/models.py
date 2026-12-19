from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class RoutingStrategy(StrEnum):
    COST = "cost"
    ESTIMATED_COST = "estimated_cost"
    LATENCY = "latency"


class TaskComplexity(StrEnum):
    SIMPLE = "simple"
    STANDARD = "standard"
    COMPLEX = "complex"


class MessageRole(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class Message(BaseModel):
    role: MessageRole
    content: str = Field(min_length=1)


class GenerationInput(BaseModel):
    messages: list[Message] = Field(min_length=1)
    model: str | None = None
    provider: str | None = None
    max_tokens: int | None = Field(default=None, gt=0)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)


class GenerateRequest(GenerationInput):
    routing_strategy: RoutingStrategy = RoutingStrategy.COST
    complexity: TaskComplexity = TaskComplexity.STANDARD
    required_capabilities: frozenset[str] = Field(default_factory=frozenset)


class Usage(BaseModel):
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)


class ExecutionStatus(StrEnum):
    COMPLETED = "completed"
    FAILED = "failed"


class RoutingAttempt(BaseModel):
    provider: str
    model: str
    outcome: Literal["succeeded", "failed"]
    failure_type: str | None = None


class RoutingDecision(BaseModel):
    strategy: RoutingStrategy
    selected_provider: str
    selected_model: str
    reason: str
    attempts: list[RoutingAttempt] = Field(default_factory=list)


class GenerateResponse(BaseModel):
    content: str
    provider: str
    model: str
    status: Literal[ExecutionStatus.COMPLETED]
    usage: Usage = Field(default_factory=Usage)
    routing_decision: RoutingDecision | None = None


class GenerateStreamEvent(BaseModel):
    event_type: Literal["chunk", "completed"]
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    content: str | None = None
    usage: Usage | None = None
    routing_decision: RoutingDecision | None = None

    @model_validator(mode="after")
    def validate_event(self) -> GenerateStreamEvent:
        if self.event_type == "chunk":
            if not self.content or self.usage is not None:
                raise ValueError("chunk events require content and cannot include usage")
        elif self.content is not None or self.usage is None:
            raise ValueError("completed events require usage and cannot include content")
        return self
