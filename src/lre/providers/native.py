import json
from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import Any

import httpx
from pydantic import SecretStr

from lre.core.exceptions import ConfigurationError, ProviderResponseError
from lre.core.models import GenerateRequest, Message, MessageRole
from lre.providers.http import HTTPProviderAdapter


class NativeProvider(HTTPProviderAdapter):
    endpoint: str

    def __init__(
        self,
        *,
        api_key: SecretStr | str,
        base_url: str | None = None,
        default_model: str | None = None,
        timeout: float = 30,
        client: httpx.AsyncClient | None = None,
        max_response_bytes: int = 10 * 1024 * 1024,
    ) -> None:
        self.key = api_key if isinstance(api_key, SecretStr) else SecretStr(api_key)
        if not self.key.get_secret_value().strip():
            raise ConfigurationError("Missing API key")
        self.default_model = default_model
        super().__init__(
            base_url=self.endpoint if base_url is None else base_url,
            timeout=timeout,
            client=client,
            max_response_bytes=max_response_bytes,
        )

    def prepare(self, request: GenerateRequest) -> tuple[str, str, list[Message]]:
        model = request.model or self.default_model
        if not model or not model.strip():
            raise ConfigurationError("A model is required")
        system = []
        turns: list[Message] = []
        for msg in request.messages:
            if msg.role == MessageRole.SYSTEM and not turns:
                system.append(msg.content)
            elif msg.role in (MessageRole.USER, MessageRole.ASSISTANT):
                turns.append(msg)
            else:
                raise ConfigurationError(
                    "Expected leading system messages and user/assistant turns"
                )
        if not turns:
            raise ConfigurationError("A conversation turn is required")
        return model, "\n\n".join(system), turns

    async def events(
        self, path: str, payload: dict[str, object], headers: dict[str, str]
    ) -> AsyncGenerator[dict[str, Any]]:
        data = []
        async with aclosing(self.post_stream_lines(path, payload, headers=headers)) as lines:
            async for line in lines:
                if line.startswith("data:"):
                    data.append(line[5:].lstrip())
                elif not line and data:
                    try:
                        event = json.loads("\n".join(data))
                    except ValueError:
                        raise ProviderResponseError("Invalid streaming JSON") from None
                    data.clear()
                    if not isinstance(event, dict) or "error" in event:
                        raise ProviderResponseError("Invalid provider event")
                    yield event
        if data:
            raise ProviderResponseError("Incomplete provider event")
