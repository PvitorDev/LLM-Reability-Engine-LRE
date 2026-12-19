from collections.abc import AsyncGenerator
from contextlib import aclosing

from pydantic import BaseModel, Field, ValidationError

from lre.core.exceptions import ConfigurationError, ProviderResponseError
from lre.core.models import (
    ExecutionStatus,
    GenerateRequest,
    GenerateResponse,
    GenerateStreamEvent,
    Usage,
)
from lre.providers.native import NativeProvider


class _Block(BaseModel):
    type: str = ""
    text: str | None = None


class _Message(BaseModel):
    model: str = Field(min_length=1)
    content: list[_Block] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)


class _Event(BaseModel):
    type: str
    message: _Message | None = None
    delta: _Block | None = None
    usage: Usage | None = None


class AnthropicProvider(NativeProvider):
    name = "anthropic"
    endpoint = "https://api.anthropic.com/v1"

    def _payload(self, request: GenerateRequest, stream: bool) -> dict[str, object]:
        model, system, turns = self.prepare(request)
        body: dict[str, object] = {
            "model": model,
            "messages": [m.model_dump(mode="json") for m in turns],
            "max_tokens": request.max_tokens or 1024,
            "stream": stream,
        }
        if system:
            body["system"] = system
        if request.temperature is not None:
            if request.temperature > 1:
                raise ConfigurationError("Anthropic temperature exceeds 1")
            body["temperature"] = request.temperature
        return body

    def _headers(self) -> dict[str, str]:
        return {"x-api-key": self.key.get_secret_value(), "anthropic-version": "2023-06-01"}

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        raw = await self.post_json(
            "/messages", self._payload(request, False), headers=self._headers()
        )
        try:
            message = _Message.model_validate(raw)
        except ValidationError:
            raise ProviderResponseError("Invalid Anthropic response") from None
        text = "".join(b.text for b in message.content if b.type == "text" and b.text)
        if not text:
            raise ProviderResponseError("Missing Anthropic text")
        return GenerateResponse(
            provider=self.name,
            model=message.model,
            content=text,
            usage=message.usage,
            status=ExecutionStatus.COMPLETED,
        )

    async def generate_stream(
        self, request: GenerateRequest
    ) -> AsyncGenerator[GenerateStreamEvent]:
        message = None
        emitted = False
        async with aclosing(
            self.events("/messages", self._payload(request, True), self._headers())
        ) as events:
            async for raw in events:
                try:
                    event = _Event.model_validate(raw)
                except ValidationError:
                    raise ProviderResponseError("Invalid Anthropic event") from None
                if event.type == "ping":
                    continue
                if event.type == "message_start" and message is None and event.message:
                    message = event.message
                    continue
                if message is None or event.type in ("message_start", "error"):
                    raise ProviderResponseError("Invalid Anthropic stream")
                if (
                    event.type == "content_block_delta"
                    and event.delta
                    and event.delta.type == "text_delta"
                    and event.delta.text
                ):
                    emitted = True
                    yield GenerateStreamEvent(
                        event_type="chunk",
                        provider=self.name,
                        model=message.model,
                        content=event.delta.text,
                    )
                elif event.type == "message_delta" and event.usage:
                    message.usage = message.usage.model_copy(
                        update=event.usage.model_dump(exclude_none=True)
                    )
                elif event.type == "message_stop" and emitted:
                    yield GenerateStreamEvent(
                        event_type="completed",
                        provider=self.name,
                        model=message.model,
                        usage=message.usage,
                    )
                    return
        raise ProviderResponseError("Incomplete Anthropic stream")
