import re
from collections.abc import AsyncGenerator
from contextlib import aclosing

from pydantic import BaseModel, Field, ValidationError

from lre.core.exceptions import ConfigurationError, ProviderResponseError
from lre.core.models import (
    ExecutionStatus,
    GenerateRequest,
    GenerateResponse,
    GenerateStreamEvent,
    MessageRole,
    Usage,
)
from lre.providers.native import NativeProvider


class _Part(BaseModel):
    text: str | None = None
    thought: bool = False


class _Content(BaseModel):
    parts: list[_Part] = Field(default_factory=list)


class _Candidate(BaseModel):
    content: _Content = Field(default_factory=_Content)
    finishReason: str | None = None


class _Metadata(BaseModel):
    promptTokenCount: int | None = Field(default=None, ge=0)
    candidatesTokenCount: int | None = Field(default=None, ge=0)
    thoughtsTokenCount: int = Field(default=0, ge=0)


class _Result(BaseModel):
    modelVersion: str | None = Field(default=None, min_length=1)
    candidates: list[_Candidate] = Field(min_length=1, max_length=1)
    usageMetadata: _Metadata = Field(default_factory=_Metadata)

    @classmethod
    def parse_response(cls, raw: object) -> "_Result":
        try:
            result = cls.model_validate(raw)
        except ValidationError:
            raise ProviderResponseError("Invalid Gemini response") from None
        if result.candidates[0].finishReason not in (None, "STOP", "MAX_TOKENS"):
            raise ProviderResponseError("Gemini generation interrupted")
        return result

    def text(self) -> str:
        return "".join(
            part.text for part in self.candidates[0].content.parts if part.text and not part.thought
        )

    def usage(self) -> Usage:
        meta = self.usageMetadata
        count = meta.candidatesTokenCount
        return Usage(
            input_tokens=meta.promptTokenCount,
            output_tokens=count + meta.thoughtsTokenCount if count is not None else None,
        )


class GeminiProvider(NativeProvider):
    name = "gemini"
    endpoint = "https://generativelanguage.googleapis.com/v1beta"

    def _payload(self, request: GenerateRequest) -> tuple[str, dict[str, object]]:
        model, system, turns = self.prepare(request)
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", model):
            raise ConfigurationError("Invalid Gemini model ID")
        config: dict[str, object] = {}
        if request.max_tokens is not None:
            config["maxOutputTokens"] = request.max_tokens
        if request.temperature is not None:
            config["temperature"] = request.temperature
        body: dict[str, object] = {
            "contents": [
                {
                    "role": "model" if m.role == MessageRole.ASSISTANT else "user",
                    "parts": [{"text": m.content}],
                }
                for m in turns
            ],
            "generationConfig": config,
        }
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        return model, body

    def _headers(self) -> dict[str, str]:
        return {"x-goog-api-key": self.key.get_secret_value()}

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        model, body = self._payload(request)
        raw = await self.post_json(
            f"/models/{model}:generateContent", body, headers=self._headers()
        )
        result = _Result.parse_response(raw)
        text = result.text()
        if not text or not result.candidates[0].finishReason:
            raise ProviderResponseError("Incomplete Gemini response")
        return GenerateResponse(
            provider=self.name,
            model=result.modelVersion or model,
            content=text,
            usage=result.usage(),
            status=ExecutionStatus.COMPLETED,
        )

    async def generate_stream(
        self, request: GenerateRequest
    ) -> AsyncGenerator[GenerateStreamEvent]:
        model, body = self._payload(request)
        path = f"/models/{model}:streamGenerateContent?alt=sse"
        emitted = False
        usage = Usage()
        async with aclosing(self.events(path, body, self._headers())) as events:
            async for raw in events:
                result = _Result.parse_response(raw)
                model = result.modelVersion or model
                usage = usage.model_copy(update=result.usage().model_dump(exclude_none=True))
                text = result.text()
                if text:
                    emitted = True
                    yield GenerateStreamEvent(
                        event_type="chunk", provider=self.name, model=model, content=text
                    )
                if result.candidates[0].finishReason:
                    if not emitted:
                        break
                    yield GenerateStreamEvent(
                        event_type="completed", provider=self.name, model=model, usage=usage
                    )
                    return
        raise ProviderResponseError("Incomplete Gemini stream")
