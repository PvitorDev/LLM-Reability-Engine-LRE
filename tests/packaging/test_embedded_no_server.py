import importlib.util

import pytest

if importlib.util.find_spec("fastapi") is not None:
    pytest.skip(
        "This contract test must run in an environment without the server extra",
        allow_module_level=True,
    )

from lre import ReliabilityEngine
from lre.core.models import (
    ExecutionStatus,
    GenerateRequest,
    GenerateResponse,
    Message,
    MessageRole,
)
from lre.providers.base import ProviderAdapter


class EmbeddedProvider(ProviderAdapter):
    @property
    def name(self) -> str:
        return "embedded"

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        return GenerateResponse(
            content=request.messages[0].content,
            provider=self.name,
            model="test-model",
            status=ExecutionStatus.COMPLETED,
        )


@pytest.mark.asyncio
async def test_public_engine_runs_embedded_without_fastapi() -> None:
    engine = ReliabilityEngine({"embedded": EmbeddedProvider()})
    response = await engine.generate(
        GenerateRequest(
            provider="embedded",
            messages=[Message(role=MessageRole.USER, content="embedded works")],
        )
    )

    assert response.content == "embedded works"
