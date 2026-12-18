import asyncio
from collections.abc import AsyncGenerator

from lre import ReliabilityEngine
from lre.core.models import (
    ExecutionStatus,
    GenerateRequest,
    GenerateResponse,
    GenerateStreamEvent,
    Message,
    MessageRole,
    Usage,
)
from lre.providers.base import ProviderAdapter


class DemoProvider(ProviderAdapter):
    @property
    def name(self) -> str:
        return "demo"

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        return GenerateResponse(
            content="This response came from the local demo provider.",
            provider=self.name,
            model=request.model or "demo-model",
            status=ExecutionStatus.COMPLETED,
            usage=Usage(input_tokens=8, output_tokens=9),
        )

    async def generate_stream(
        self,
        request: GenerateRequest,
    ) -> AsyncGenerator[GenerateStreamEvent]:
        for content in ("This response ", "is streamed locally."):
            yield GenerateStreamEvent(
                event_type="chunk",
                provider=self.name,
                model=request.model or "demo-model",
                content=content,
            )
        yield GenerateStreamEvent(
            event_type="completed",
            provider=self.name,
            model=request.model or "demo-model",
            usage=Usage(input_tokens=8, output_tokens=7),
        )


async def main() -> None:
    engine = ReliabilityEngine({"demo": DemoProvider()})
    request = GenerateRequest(
        provider="demo",
        model="demo-model",
        messages=[Message(role=MessageRole.USER, content="Demonstrate the SDK")],
    )

    response = await engine.generate(request)
    print(response.model_dump_json(indent=2))

    async for event in engine.generate_stream(request):
        if event.content:
            print(event.content, end="", flush=True)
    print()


if __name__ == "__main__":
    asyncio.run(main())
