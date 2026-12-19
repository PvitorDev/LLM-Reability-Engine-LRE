import asyncio
import re
from dataclasses import dataclass, field
from time import perf_counter
from urllib.parse import urlsplit

import httpx
from pydantic import SecretStr

from lre.config.settings import LRESettings
from lre.core.engine import ReliabilityEngine
from lre.core.models import GenerateRequest, Message, MessageRole, Usage
from lre.providers import (
    AnthropicProvider,
    GeminiProvider,
    OllamaProvider,
    OpenAIProvider,
    ProviderAdapter,
)

LOCAL = ("ollama", "compatible")
REMOTE: dict[str, type[GeminiProvider] | type[OpenAIProvider] | type[AnthropicProvider]] = {
    "gemini": GeminiProvider,
    "openai": OpenAIProvider,
    "anthropic": AnthropicProvider,
}
NAMES = (*LOCAL, *REMOTE)


@dataclass(frozen=True)
class Target:
    name: str
    model: str = ""
    skip: str = ""
    url: str = ""
    key: SecretStr | None = field(default=None, repr=False)

    def build(self, client: httpx.AsyncClient) -> ProviderAdapter:
        if self.skip:
            raise ValueError("Target disabled")
        if self.name == "ollama":
            return OllamaProvider(
                base_url=self.url, think=False, client=client, default_model=self.model
            )
        if self.name == "compatible":
            return OpenAIProvider(
                base_url=self.url + "/v1",
                api_key="ollama",
                reasoning_effort="none",
                client=client,
                default_model=self.model,
            )
        if self.key is None:
            raise ValueError("API key required")
        return REMOTE[self.name](api_key=self.key, client=client, default_model=self.model)


def configure(name: str, settings: LRESettings, *, live: bool, external: bool) -> Target:
    if not live:
        return Target(name, skip="requires --live")
    if name in LOCAL:
        url = settings.ollama_base_url.rstrip("/")
        parsed = urlsplit(url)
        if (
            parsed.scheme != "http"
            or parsed.hostname not in ("localhost", "127.0.0.1", "::1")
            or parsed.username
            or parsed.path
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("Use a local Ollama URL")
        model = settings.ollama_model or ""
        if not model:
            return Target(name, skip="missing LRE_OLLAMA_MODEL")
        if "cloud" in model.lower():
            raise ValueError("Use a local model")
        return Target(name, model, url=url)
    if not external:
        return Target(name, skip="requires --external")
    key = getattr(settings, name + "_api_key")
    model = getattr(settings, name + "_model")
    if not key or not key.get_secret_value().strip() or not model:
        return Target(name, skip="missing key or model")
    return Target(name, model, key=key)


@dataclass(frozen=True)
class Result:
    name: str
    status: str
    detail: str
    model: str = ""
    seconds: float = 0
    input_tokens: int = 0
    output_tokens: int = 0


def counts(usage: Usage | None) -> tuple[int, int]:
    if not usage or not usage.input_tokens or not usage.output_tokens:
        raise ValueError("Missing usage")
    return usage.input_tokens, usage.output_tokens


async def validate(target: Target, client: httpx.AsyncClient) -> Result:
    if target.skip:
        return Result(target.name, "SKIPPED", target.skip)
    start = perf_counter()
    stage = "setup"
    try:
        provider = target.build(client)
        engine = ReliabilityEngine({provider.name: provider})
        try:
            request = GenerateRequest(
                provider=provider.name,
                model=target.model,
                max_tokens=16 if target.name in LOCAL else 96,
                messages=[Message(role=MessageRole.USER, content="Reply with just the word OK.")],
            )
            stage = "generation"
            async with asyncio.timeout(35):
                response = await engine.generate(request)
            if not response.content.strip():
                raise ValueError("Missing text")
            inputs, outputs = counts(response.usage)
            stage = "stream"
            content = []
            completed = 0
            async with asyncio.timeout(35):
                async for event in engine.generate_stream(request):
                    if event.event_type == "chunk":
                        content.append(event.content or "")
                    else:
                        completed += 1
                        i, o = counts(event.usage)
                        inputs += i
                        outputs += o
            if completed != 1 or not "".join(content).strip():
                raise ValueError("Incomplete stream")
            return Result(
                target.name,
                "PASSED",
                "generation + stream",
                response.model,
                round(perf_counter() - start, 2),
                inputs,
                outputs,
            )
        finally:
            await engine.aclose()
    except Exception as exc:
        match = re.search(r"HTTP [1-5][0-9]{2}", str(exc))
        status = f" / {match[0]}" if match else ""
        return Result(
            target.name,
            "FAILED",
            f"{stage} / {type(exc).__name__}{status}",
            target.model,
            round(perf_counter() - start, 2),
        )
