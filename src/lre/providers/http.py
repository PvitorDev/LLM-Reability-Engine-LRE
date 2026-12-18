import httpx

from lre.core.exceptions import (
    ProviderAuthenticationError,
    ProviderError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from lre.providers.base import ProviderAdapter


class HTTPProviderAdapter(ProviderAdapter):
    def __init__(
        self,
        *,
        base_url: str,
        timeout: float,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._client = client or httpx.AsyncClient(timeout=timeout)
        self._owns_client = client is None

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def post_json(
        self,
        path: str,
        payload: dict[str, object],
        *,
        headers: dict[str, str] | None = None,
    ) -> object:
        try:
            response = await self._client.post(
                f"{self._base_url}{path}",
                json=payload,
                headers=headers,
            )
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(f"{self.name} request timed out") from exc
        except httpx.RequestError as exc:
            raise ProviderUnavailableError(f"{self.name} could not be reached") from exc

        self._raise_for_status(response)

        try:
            return response.json()
        except ValueError as exc:
            raise ProviderResponseError(f"{self.name} returned invalid JSON") from exc

    def _raise_for_status(self, response: httpx.Response) -> None:
        status_code = response.status_code
        if status_code < 400:
            return
        if status_code in (401, 403):
            raise ProviderAuthenticationError(
                f"{self.name} rejected the configured credentials (HTTP {status_code})"
            )
        if status_code in (408, 504):
            raise ProviderTimeoutError(f"{self.name} request timed out (HTTP {status_code})")
        if status_code == 429:
            raise ProviderRateLimitError(f"{self.name} rate limit reached")
        if status_code >= 500:
            raise ProviderUnavailableError(
                f"{self.name} is unavailable (HTTP {status_code})"
            )
        raise ProviderError(f"{self.name} rejected the request (HTTP {status_code})")
