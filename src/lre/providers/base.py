from abc import ABC, abstractmethod

from lre.core.models import GenerateRequest, GenerateResponse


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
