from collections.abc import Mapping

from lre.core.exceptions import ProviderUnavailableError
from lre.core.models import GenerateRequest, GenerateResponse
from lre.providers.base import ProviderAdapter


class ReliabilityEngine:
    def __init__(self, providers: Mapping[str, ProviderAdapter] | None = None) -> None:
        self._providers = dict(providers or {})

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        provider_name = request.provider
        if provider_name is None:
            raise ProviderUnavailableError("A provider must be selected")

        provider = self._providers.get(provider_name)
        if provider is None:
            raise ProviderUnavailableError(f"Provider '{provider_name}' is not configured")

        return await provider.generate(request)
