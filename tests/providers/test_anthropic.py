import json

import httpx
import pytest

from lre.core.exceptions import ConfigurationError, ProviderResponseError
from lre.core.models import Message, MessageRole
from lre.providers.anthropic import AnthropicProvider

from .contract import ProviderContract, sse


class TestAnthropic(ProviderContract):
    adapter = AnthropicProvider
    response = {
        "model": "demo",
        "content": [{"type": "text", "text": "Hi"}],
        "usage": {"input_tokens": 3, "output_tokens": 2},
    }
    stream = sse(
        {"type": "message_start", "message": {"model": "demo", "usage": {"input_tokens": 3}}},
        {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hi"}},
        {"type": "message_delta", "usage": {"output_tokens": 2}},
        {"type": "message_stop"},
    )

    async def test_payload(self):
        def handle(req):
            body = json.loads(req.content)
            assert "client-value" not in str(req.url)
            assert req.headers["x-api-key"] == "client-value"
            assert req.headers["anthropic-version"] == "2023-06-01"
            assert req.url.path == "/v1/messages"
            assert body["system"] == "rules"
            assert body["messages"] == [{"role": "user", "content": "Hello"}]
            assert body["max_tokens"] == 10
            return httpx.Response(200, json=self.response)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            await self.create(client).generate(
                self.request.model_copy(
                    update={
                        "messages": [
                            Message(role=MessageRole.SYSTEM, content="rules"),
                            *self.request.messages,
                        ]
                    }
                )
            )

    async def test_invalid_inputs(self):
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda req: pytest.fail())
        ) as client:
            with pytest.raises(ConfigurationError):
                await self.create(client).generate(
                    self.request.model_copy(
                        update={"messages": [Message(role=MessageRole.TOOL, content="result")]}
                    )
                )

    async def test_truncated_stream(self):
        partial = self.stream.rstrip().rsplit("\n\n", 1)[0]
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda req: httpx.Response(200, text=partial))
        ) as client:
            with pytest.raises(ProviderResponseError):
                async for event in self.create(client).generate_stream(self.request):
                    assert event.event_type != "completed"
