from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator

from lre.core.exceptions import ProviderStreamingUnsupportedError
from lre.core.models import GenerateRequest, GenerateResponse, GenerateStreamEvent


class ProviderAdapter(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        raise NotImplementedError

    async def aclose(self) -> None:
        return None

    def generate_stream(
        self,
        request: GenerateRequest,
    ) -> AsyncGenerator[GenerateStreamEvent]:
        raise ProviderStreamingUnsupportedError(
            f"Provider '{self.name}' does not implement streaming"
        )
