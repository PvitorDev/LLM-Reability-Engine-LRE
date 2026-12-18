import pytest

from lre.core.engine import ReliabilityEngine
from lre.core.exceptions import ProviderUnavailableError
from lre.core.models import GenerateRequest, Message, MessageRole


@pytest.mark.asyncio
async def test_engine_requires_a_selected_provider() -> None:
    engine = ReliabilityEngine()
    request = GenerateRequest(
        messages=[Message(role=MessageRole.USER, content="Hello")],
    )

    with pytest.raises(ProviderUnavailableError):
        await engine.generate(request)


@pytest.mark.asyncio
async def test_engine_rejects_unknown_provider() -> None:
    engine = ReliabilityEngine()
    request = GenerateRequest(
        provider="unknown",
        messages=[Message(role=MessageRole.USER, content="Hello")],
    )

    with pytest.raises(ProviderUnavailableError, match="unknown"):
        await engine.generate(request)
