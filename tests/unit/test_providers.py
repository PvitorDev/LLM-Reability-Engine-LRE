import json

import httpx
import pytest

from lre.core.exceptions import (
    ProviderAuthenticationError,
    ProviderRateLimitError,
    ProviderResponseError,
)
from lre.core.models import GenerateRequest, Message, MessageRole
from lre.providers.ollama import OllamaProvider
from lre.providers.openai import OpenAIProvider


def _request() -> GenerateRequest:
    return GenerateRequest(
        model="test-model",
        messages=[Message(role=MessageRole.USER, content="Hello")],
        max_tokens=25,
        temperature=0.2,
    )


@pytest.mark.asyncio
async def test_openai_provider_maps_chat_response_and_usage() -> None:
    received: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        received["url"] = str(request.url)
        received["authorization"] = request.headers["Authorization"]
        received["model"] = json.loads(request.content)["model"]
        return httpx.Response(
            200,
            json={
                "model": "test-model",
                "choices": [{"message": {"content": "Hello back"}}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 3},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAIProvider(
            api_key="test-secret",
            base_url="https://openai.test/v1",
            client=client,
        )
        response = await provider.generate(_request())

    assert response.content == "Hello back"
    assert response.provider == "openai"
    assert response.usage.input_tokens == 4
    assert response.usage.output_tokens == 3
    assert received["url"] == "https://openai.test/v1/chat/completions"
    assert received["authorization"] == "Bearer test-secret"
    assert received["model"] == "test-model"


@pytest.mark.asyncio
async def test_ollama_provider_maps_chat_response_and_options() -> None:
    received: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        received["url"] = str(request.url)
        received["options"] = json.dumps(json.loads(request.content)["options"])
        return httpx.Response(
            200,
            json={
                "model": "test-model",
                "message": {"role": "assistant", "content": "Local answer"},
                "prompt_eval_count": 6,
                "eval_count": 5,
                "done": True,
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = OllamaProvider(
            base_url="http://ollama.test",
            client=client,
        )
        response = await provider.generate(_request())

    assert response.content == "Local answer"
    assert response.provider == "ollama"
    assert response.usage.input_tokens == 6
    assert response.usage.output_tokens == 5
    assert received["url"] == "http://ollama.test/api/chat"
    assert received["options"] == '{"num_predict": 25, "temperature": 0.2}'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_code", "exception_type"),
    [
        (401, ProviderAuthenticationError),
        (429, ProviderRateLimitError),
    ],
)
async def test_openai_provider_classifies_http_errors(
    status_code: int,
    exception_type: type[Exception],
) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, json={"error": "details are not exposed"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAIProvider(api_key="test-secret", client=client)

        with pytest.raises(exception_type):
            await provider.generate(_request())


@pytest.mark.asyncio
async def test_openai_provider_rejects_malformed_completion() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": []})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAIProvider(api_key="test-secret", client=client)

        with pytest.raises(ProviderResponseError):
            await provider.generate(_request())
