import json
from collections.abc import AsyncGenerator
from contextlib import aclosing

import httpx
from pydantic import BaseModel, Field, ValidationError

from lre.core.exceptions import ConfigurationError, ProviderResponseError
from lre.core.models import (
    ExecutionStatus,
    GenerateRequest,
    GenerateResponse,
    GenerateStreamEvent,
    Usage,
)
from lre.providers.http import HTTPProviderAdapter


class _OllamaMessage(BaseModel):
    content: str


class _OllamaChatResponse(BaseModel):
    model: str = Field(min_length=1)
    message: _OllamaMessage
    prompt_eval_count: int | None = Field(default=None, ge=0)
    eval_count: int | None = Field(default=None, ge=0)


class _OllamaStreamChunk(BaseModel):
    model: str = Field(min_length=1)
    message: _OllamaMessage | None = None
    done: bool = False
    prompt_eval_count: int | None = Field(default=None, ge=0)
    eval_count: int | None = Field(default=None, ge=0)


class OllamaProvider(HTTPProviderAdapter):
    name = "ollama"

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:11434",
        default_model: str | None = None,
        think: bool | None = None,
        timeout: float = 30.0,
        client: httpx.AsyncClient | None = None,
        max_response_bytes: int = 10 * 1024 * 1024,
    ) -> None:
        super().__init__(
            base_url=base_url,
            timeout=timeout,
            client=client,
            max_response_bytes=max_response_bytes,
        )
        self._default_model = default_model
        self._think = think

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        model = request.model or self._default_model
        if model is None:
            raise ConfigurationError("An Ollama model must be selected")

        payload: dict[str, object] = {
            "model": model,
            "messages": [message.model_dump(mode="json") for message in request.messages],
            "stream": False,
        }
        if self._think is not None:
            payload["think"] = self._think
        options: dict[str, object] = {}
        if request.max_tokens is not None:
            options["num_predict"] = request.max_tokens
        if request.temperature is not None:
            options["temperature"] = request.temperature
        if options:
            payload["options"] = options

        result = await self.post_json("/api/chat", payload)
        try:
            completion = _OllamaChatResponse.model_validate(result)
        except ValidationError as exc:
            raise ProviderResponseError("Ollama returned an invalid chat completion") from exc

        return GenerateResponse(
            content=completion.message.content,
            provider=self.name,
            model=completion.model,
            status=ExecutionStatus.COMPLETED,
            usage=Usage(
                input_tokens=completion.prompt_eval_count,
                output_tokens=completion.eval_count,
            ),
        )

    async def generate_stream(
        self,
        request: GenerateRequest,
    ) -> AsyncGenerator[GenerateStreamEvent]:
        model = request.model or self._default_model
        if model is None:
            raise ConfigurationError("An Ollama model must be selected")

        payload: dict[str, object] = {
            "model": model,
            "messages": [message.model_dump(mode="json") for message in request.messages],
            "stream": True,
        }
        if self._think is not None:
            payload["think"] = self._think
        options: dict[str, object] = {}
        if request.max_tokens is not None:
            options["num_predict"] = request.max_tokens
        if request.temperature is not None:
            options["temperature"] = request.temperature
        if options:
            payload["options"] = options

        completion_model = model
        input_tokens: int | None = None
        output_tokens: int | None = None
        received_done = False
        lines = self.post_stream_lines("/api/chat", payload)
        async with aclosing(lines):
            async for line in lines:
                if not line:
                    continue
                try:
                    chunk = _OllamaStreamChunk.model_validate(json.loads(line))
                except (TypeError, ValueError, ValidationError) as exc:
                    raise ProviderResponseError(
                        "Ollama returned an invalid streaming chunk"
                    ) from exc

                completion_model = chunk.model
                if chunk.message is not None and chunk.message.content:
                    yield GenerateStreamEvent(
                        event_type="chunk",
                        provider=self.name,
                        model=completion_model,
                        content=chunk.message.content,
                    )
                if chunk.prompt_eval_count is not None:
                    input_tokens = chunk.prompt_eval_count
                if chunk.eval_count is not None:
                    output_tokens = chunk.eval_count
                if chunk.done:
                    received_done = True
                    break

        if not received_done:
            raise ProviderResponseError("Ollama stream ended before completion")
        yield GenerateStreamEvent(
            event_type="completed",
            provider=self.name,
            model=completion_model,
            usage=Usage(input_tokens=input_tokens, output_tokens=output_tokens),
        )
