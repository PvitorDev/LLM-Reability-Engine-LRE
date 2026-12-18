import json
from collections.abc import AsyncIterator

import httpx
import pytest

from lre.core.exceptions import (
    ConfigurationError,
    ProviderAuthenticationError,
    ProviderError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderResponseTooLargeError,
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
            api_key="example-openai-key",
            base_url="https://openai.test/v1",
            client=client,
        )
        response = await provider.generate(_request())

    assert response.content == "Hello back"
    assert response.provider == "openai"
    assert response.usage.input_tokens == 4
    assert response.usage.output_tokens == 3
    assert received["url"] == "https://openai.test/v1/chat/completions"
    assert received["authorization"] == "Bearer example-openai-key"
    assert received["model"] == "test-model"


@pytest.mark.asyncio
async def test_openai_provider_keeps_unreported_usage_unknown() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "test-model",
                "choices": [{"message": {"content": "No usage data"}}],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAIProvider(api_key="example-openai-key", client=client)
        response = await provider.generate(_request())

    assert response.usage.input_tokens is None
    assert response.usage.output_tokens is None


@pytest.mark.asyncio
async def test_openai_provider_streams_content_and_final_usage() -> None:
    received: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        received["stream"] = payload["stream"]
        received["stream_options"] = payload["stream_options"]
        received["authorization"] = request.headers["Authorization"]
        return httpx.Response(
            200,
            text=(
                'data: {"model":"test-model","choices":[{"delta":{"content":"Hello"}}]}\n\n'
                'data: {"model":"test-model","choices":[],"usage":'
                '{"prompt_tokens":4,"completion_tokens":2}}\n\n'
                "data: [DONE]\n\n"
            ),
            headers={"content-type": "text/event-stream"},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAIProvider(api_key="example-openai-key", client=client)
        events = [event async for event in provider.generate_stream(_request())]

    assert [event.content for event in events if event.event_type == "chunk"] == [
        "Hello"
    ]
    completion = events[-1]
    assert completion.event_type == "completed"
    assert completion.usage is not None
    assert completion.usage.input_tokens == 4
    assert completion.usage.output_tokens == 2
    assert received == {
        "stream": True,
        "stream_options": {"include_usage": True},
        "authorization": "Bearer example-openai-key",
    }


@pytest.mark.asyncio
async def test_openai_provider_rejects_stream_without_done_marker() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text='data: {"model":"test-model","choices":[]}\n\n',
            headers={"content-type": "text/event-stream"},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAIProvider(api_key="example-openai-key", client=client)

        with pytest.raises(ProviderResponseError, match="ended before completion"):
            _ = [event async for event in provider.generate_stream(_request())]


@pytest.mark.asyncio
async def test_openai_provider_enforces_stream_response_size_limit() -> None:
    class OversizedStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b"data: " + b"x" * 256

        async def aclose(self) -> None:
            return None

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=OversizedStream())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAIProvider(
            api_key="example-openai-key",
            client=client,
            max_response_bytes=128,
        )

        with pytest.raises(ProviderResponseTooLargeError, match="size limit"):
            _ = [event async for event in provider.generate_stream(_request())]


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
            base_url="https://ollama.test",
            client=client,
        )
        response = await provider.generate(_request())

    assert response.content == "Local answer"
    assert response.provider == "ollama"
    assert response.usage.input_tokens == 6
    assert response.usage.output_tokens == 5
    assert received["url"] == "https://ollama.test/api/chat"
    assert received["options"] == '{"num_predict": 25, "temperature": 0.2}'


@pytest.mark.asyncio
async def test_ollama_provider_streams_content_and_final_usage() -> None:
    received: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        received["stream"] = payload["stream"]
        return httpx.Response(
            200,
            text=(
                '{"model":"test-model","message":{"content":"Hello"},"done":false}\n'
                '{"model":"test-model","message":{"content":""},"done":true,'
                '"prompt_eval_count":5,"eval_count":3}\n'
            ),
            headers={"content-type": "application/x-ndjson"},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = OllamaProvider(base_url="https://ollama.test", client=client)
        events = [event async for event in provider.generate_stream(_request())]

    assert [event.content for event in events if event.event_type == "chunk"] == [
        "Hello"
    ]
    completion = events[-1]
    assert completion.event_type == "completed"
    assert completion.usage is not None
    assert completion.usage.input_tokens == 5
    assert completion.usage.output_tokens == 3
    assert received["stream"] is True


@pytest.mark.asyncio
async def test_ollama_provider_keeps_unreported_usage_unknown() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "test-model",
                "message": {"role": "assistant", "content": "No usage data"},
                "done": True,
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = OllamaProvider(base_url="https://ollama.test", client=client)
        response = await provider.generate(_request())

    assert response.usage.input_tokens is None
    assert response.usage.output_tokens is None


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
        provider = OpenAIProvider(api_key="example-openai-key", client=client)

        with pytest.raises(exception_type):
            await provider.generate(_request())


@pytest.mark.asyncio
async def test_openai_provider_rejects_malformed_completion() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": []})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAIProvider(api_key="example-openai-key", client=client)

        with pytest.raises(ProviderResponseError):
            await provider.generate(_request())


@pytest.mark.parametrize(
    "base_url",
    [
        "",
        "ftp://openai.test/v1",
        "http://openai.test/v1",
        "http://127.0.0.2:11434",
        "https://",
        "https://user@openai.test/v1",
        "https://openai.test/v1?token=secret",
        "https://bad host/v1",
        "https://openai.test:invalid/v1",
        "https://openai.test..",
    ],
)
def test_provider_rejects_invalid_or_insecure_base_urls(base_url: str) -> None:
    with pytest.raises(ConfigurationError):
        OpenAIProvider(api_key="example-openai-key", base_url=base_url)


@pytest.mark.parametrize(
    "base_url",
    [
        "https://openai.test/v1",
        "http://localhost:11434",
        "http://127.0.0.1:11434",
        "http://[::1]:11434",
    ],
)
def test_provider_accepts_https_or_explicit_loopback(base_url: str) -> None:
    provider = OpenAIProvider(api_key="example-openai-key", base_url=base_url)

    assert provider._base_url == base_url


def test_provider_rejects_non_positive_response_limit() -> None:
    with pytest.raises(ConfigurationError, match="must be positive"):
        OpenAIProvider(api_key="example-openai-key", max_response_bytes=0)


@pytest.mark.asyncio
async def test_provider_rejects_response_larger_than_configured_limit() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "test-model",
                "choices": [{"message": {"content": "x" * 1000}}],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAIProvider(
            api_key="example-openai-key",
            client=client,
            max_response_bytes=128,
        )

        with pytest.raises(ProviderResponseTooLargeError, match="size limit"):
            await provider.generate(_request())


@pytest.mark.asyncio
async def test_provider_rejects_chunked_response_larger_than_configured_limit() -> None:
    class ChunkedBody(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b'{"model":"test-model","choices":[{"message":{"content":"'
            yield b"x" * 256
            yield b'"}}]}'

        async def aclose(self) -> None:
            return None

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=ChunkedBody())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAIProvider(
            api_key="example-openai-key",
            client=client,
            max_response_bytes=128,
        )

        with pytest.raises(ProviderResponseTooLargeError, match="size limit"):
            await provider.generate(_request())


@pytest.mark.asyncio
async def test_provider_does_not_follow_redirects_even_with_shared_client() -> None:
    requests: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(str(request.url))
        return httpx.Response(307, headers={"Location": "https://redirect.test"})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        follow_redirects=True,
    ) as client:
        provider = OpenAIProvider(api_key="example-openai-key", client=client)

        with pytest.raises(ProviderError, match="redirects are not followed"):
            await provider.generate(_request())

    assert len(requests) == 1
