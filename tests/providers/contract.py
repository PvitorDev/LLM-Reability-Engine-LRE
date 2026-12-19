import json

import httpx
import pytest

from lre.core.exceptions import (
    ProviderAuthenticationError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderUnavailableError,
)
from lre.core.models import GenerateRequest, Message, MessageRole, Usage
from lre.providers.http import HTTPProviderAdapter


class ProviderContract:
    adapter: type[HTTPProviderAdapter]
    response: dict
    stream: str
    options = {"api_key": "client-value"}
    request = GenerateRequest(
        messages=[Message(role=MessageRole.USER, content="Hello")], max_tokens=10
    )

    def create(self, client):
        return self.adapter(default_model="demo", client=client, **self.options)

    async def test_generation(self):
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda req: httpx.Response(200, json=self.response))
        ) as client:
            provider = self.create(client)
            result = await provider.generate(self.request)
            assert (result.provider, result.model, result.content) == (provider.name, "demo", "Hi")
            assert result.usage == Usage(input_tokens=3, output_tokens=2)
            await provider.aclose()
            assert not client.is_closed

    async def test_stream(self):
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda req: httpx.Response(200, text=self.stream))
        ) as client:
            provider = self.create(client)
            events = [event async for event in provider.generate_stream(self.request)]
            assert [event.event_type for event in events] == ["chunk", "completed"]
            assert events[0].content == "Hi"
            assert events[-1].usage == Usage(input_tokens=3, output_tokens=2)
            assert all(e.provider == provider.name and e.model == "demo" for e in events)

    @pytest.mark.parametrize(
        ("status", "error"),
        [
            (401, ProviderAuthenticationError),
            (429, ProviderRateLimitError),
            (503, ProviderUnavailableError),
            (200, ProviderResponseError),
        ],
    )
    @pytest.mark.parametrize("streaming", [True, False])
    async def test_failures(self, status, error, streaming):
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(status, json={"error": "private"})
            )
        ) as client:
            provider = self.create(client)
            with pytest.raises(error) as failure:
                if streaming:
                    async for _ in provider.generate_stream(self.request):
                        pytest.fail("Invalid stream emitted content")
                else:
                    await provider.generate(self.request)
            assert "private" not in str(failure.value)


def sse(*events):
    return "".join("data: " + json.dumps(event) + "\n\n" for event in events)
