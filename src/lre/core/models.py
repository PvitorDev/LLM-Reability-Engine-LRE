from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class MessageRole(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class Message(BaseModel):
    role: MessageRole
    content: str = Field(min_length=1)


class GenerateRequest(BaseModel):
    messages: list[Message] = Field(min_length=1)
    model: str | None = None
    provider: str | None = None
    max_tokens: int | None = Field(default=None, gt=0)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)


class Usage(BaseModel):
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)


class ExecutionStatus(StrEnum):
    COMPLETED = "completed"
    FAILED = "failed"


class GenerateResponse(BaseModel):
    content: str
    provider: str
    model: str
    status: Literal[ExecutionStatus.COMPLETED]
    usage: Usage = Field(default_factory=Usage)
