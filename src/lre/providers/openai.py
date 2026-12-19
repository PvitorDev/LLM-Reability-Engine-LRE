import json
from collections.abc import AsyncGenerator
from contextlib import aclosing

import httpx
from pydantic import BaseModel, Field, SecretStr, ValidationError

from lre.core.exceptions import ConfigurationError, ProviderResponseError
from lre.core.models import (
    ExecutionStatus,
    GenerateRequest,
    GenerateResponse,
    GenerateStreamEvent,
    Usage,
)
from lre.providers.http import HTTPProviderAdapter


class _OpenAIMessage(BaseModel):
    content: str | None


class _OpenAIChoice(BaseModel):
    message: _OpenAIMessage


class _OpenAIUsage(BaseModel):
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)


class _OpenAICompletion(BaseModel):
    model: str = Field(min_length=1)
    choices: list[_OpenAIChoice] = Field(min_length=1)
    usage: _OpenAIUsage | None = None


class _OpenAIStreamDelta(BaseModel):
    content: str | None = None


class _OpenAIStreamChoice(BaseModel):
    delta: _OpenAIStreamDelta


class _OpenAIStreamChunk(BaseModel):
    model: str | None = None
    choices: list[_OpenAIStreamChoice] = Field(default_factory=list)
    usage: _OpenAIUsage | None = None


class OpenAIProvider(HTTPProviderAdapter):
    name = "openai"

    def __init__(
        self,
        *,
        api_key: SecretStr | str,
        base_url: str = "https://api.openai.com/v1",
        default_model: str | None = None,
        reasoning_effort: str | None = None,
        timeout: float = 30.0,
        client: httpx.AsyncClient | None = None,
        max_response_bytes: int = 10 * 1024 * 1024,
    ) -> None:
        self._api_key = api_key if isinstance(api_key, SecretStr) else SecretStr(api_key)
        if not self._api_key.get_secret_value().strip():
            raise ConfigurationError("OpenAI API key must not be empty")
        super().__init__(
            base_url=base_url,
            timeout=timeout,
            client=client,
            max_response_bytes=max_response_bytes,
        )
        self._default_model = default_model
        self._reasoning_effort = reasoning_effort

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        model = request.model or self._default_model
        if model is None:
            raise ConfigurationError("An OpenAI model must be selected")

        payload: dict[str, object] = {
            "model": model,
            "messages": [message.model_dump(mode="json") for message in request.messages],
            "stream": False,
        }
        if self._reasoning_effort is not None:
            payload["reasoning_effort"] = self._reasoning_effort
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        if request.temperature is not None:
            payload["temperature"] = request.temperature

        result = await self.post_json(
            "/chat/completions",
            payload,
            headers={"Authorization": f"Bearer {self._api_key.get_secret_value()}"},
        )
        try:
            completion = _OpenAICompletion.model_validate(result)
        except ValidationError as exc:
            raise ProviderResponseError("OpenAI returned an invalid chat completion") from exc

        content = completion.choices[0].message.content
        if content is None:
            raise ProviderResponseError("OpenAI returned a completion without text content")

        usage = completion.usage
        return GenerateResponse(
            content=content,
            provider=self.name,
            model=completion.model,
            status=ExecutionStatus.COMPLETED,
            usage=Usage(
                input_tokens=usage.prompt_tokens if usage else None,
                output_tokens=usage.completion_tokens if usage else None,
            ),
        )

    async def generate_stream(
        self,
        request: GenerateRequest,
    ) -> AsyncGenerator[GenerateStreamEvent]:
        model = request.model or self._default_model
        if model is None:
            raise ConfigurationError("An OpenAI model must be selected")

        payload: dict[str, object] = {
            "model": model,
            "messages": [message.model_dump(mode="json") for message in request.messages],
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self._reasoning_effort is not None:
            payload["reasoning_effort"] = self._reasoning_effort
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        if request.temperature is not None:
            payload["temperature"] = request.temperature

        completion_model = model
        usage: _OpenAIUsage | None = None
        received_done = False
        lines = self.post_stream_lines(
            "/chat/completions",
            payload,
            headers={"Authorization": f"Bearer {self._api_key.get_secret_value()}"},
        )
        async with aclosing(lines):
            async for line in lines:
                if not line or line.startswith(":") or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    received_done = True
                    break
                try:
                    chunk = _OpenAIStreamChunk.model_validate(json.loads(data))
                except (TypeError, ValueError, ValidationError) as exc:
                    raise ProviderResponseError(
                        "OpenAI returned an invalid streaming chunk"
                    ) from exc

                if chunk.model:
                    completion_model = chunk.model
                if chunk.usage is not None:
                    usage = chunk.usage
                for choice in chunk.choices:
                    if choice.delta.content:
                        yield GenerateStreamEvent(
                            event_type="chunk",
                            provider=self.name,
                            model=completion_model,
                            content=choice.delta.content,
                        )

        if not received_done:
            raise ProviderResponseError("OpenAI stream ended before completion")
        yield GenerateStreamEvent(
            event_type="completed",
            provider=self.name,
            model=completion_model,
            usage=Usage(
                input_tokens=usage.prompt_tokens if usage else None,
                output_tokens=usage.completion_tokens if usage else None,
            ),
        )
