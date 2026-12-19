import json

import httpx
import pytest

from lre.core.exceptions import ConfigurationError, ProviderResponseError
from lre.core.models import Message, MessageRole
from lre.providers.gemini import GeminiProvider

from .contract import ProviderContract, sse


class TestGemini(ProviderContract):
    adapter = GeminiProvider
    response = {
        "modelVersion": "demo",
        "candidates": [
            {
                "content": {"parts": [{"thought": True, "text": "hidden"}, {"text": "Hi"}]},
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2},
    }
    stream = sse(
        {**response, "candidates": [{"content": {"parts": [{"text": "Hi"}]}}]},
        {"candidates": [{"finishReason": "STOP"}], "usageMetadata": response["usageMetadata"]},
    )

    async def test_payload(self):
        def handle(req):
            body = json.loads(req.content)
            assert "client-value" not in str(req.url)
            assert req.headers["x-goog-api-key"] == "client-value"
            assert req.url.path == "/v1beta/models/demo:generateContent"
            assert body["systemInstruction"]["parts"] == [{"text": "rules"}]
            assert body["contents"] == [{"role": "user", "parts": [{"text": "Hello"}]}]
            assert body["generationConfig"]["maxOutputTokens"] == 10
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
