import ipaddress
import json
import re
from collections.abc import AsyncGenerator
from urllib.parse import urlsplit

import httpx

from lre.core.exceptions import (
    ConfigurationError,
    ProviderAuthenticationError,
    ProviderError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderResponseTooLargeError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from lre.providers.base import ProviderAdapter

_DEFAULT_MAX_RESPONSE_BYTES = 10 * 1024 * 1024
_HOST_LABEL = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?$")


def _validate_base_url(base_url: str) -> str:
    if not base_url or base_url != base_url.strip() or any(
        ord(character) <= 32 or ord(character) == 127 for character in base_url
    ):
        raise ConfigurationError("Provider base URL is invalid")

    try:
        parsed = urlsplit(base_url)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as exc:
        raise ConfigurationError("Provider base URL is invalid") from exc

    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise ConfigurationError("Provider base URL must use HTTP or HTTPS")
    if not parsed.netloc or hostname is None or parsed.netloc.endswith(":"):
        raise ConfigurationError("Provider base URL must include a host")
    if parsed.username is not None or parsed.password is not None:
        raise ConfigurationError("Provider base URL must not include credentials")
    if parsed.query or parsed.fragment:
        raise ConfigurationError("Provider base URL must not include a query or fragment")
    if port is not None and not 1 <= port <= 65535:
        raise ConfigurationError("Provider base URL port is invalid")

    if "%" in hostname:
        raise ConfigurationError("Provider base URL host is invalid")
    normalized_host = hostname[:-1].lower() if hostname.endswith(".") else hostname.lower()
    if not normalized_host:
        raise ConfigurationError("Provider base URL must include a valid host")

    try:
        address = ipaddress.ip_address(normalized_host)
    except ValueError as ip_error:
        try:
            ascii_host = normalized_host.encode("idna").decode("ascii")
        except UnicodeError as unicode_error:
            raise ConfigurationError(
                "Provider base URL host is invalid"
            ) from unicode_error
        labels = ascii_host.split(".")
        if len(ascii_host) > 253 or not all(
            _HOST_LABEL.fullmatch(label) for label in labels
        ):
            raise ConfigurationError("Provider base URL host is invalid") from ip_error
        is_loopback = ascii_host == "localhost"
    else:
        is_loopback = address in {
            ipaddress.IPv4Address("127.0.0.1"),
            ipaddress.IPv6Address("::1"),
        }

    if scheme == "http" and not is_loopback:
        raise ConfigurationError("HTTP is allowed only for loopback provider hosts")

    return base_url.rstrip("/")


class HTTPProviderAdapter(ProviderAdapter):
    def __init__(
        self,
        *,
        base_url: str,
        timeout: float,
        client: httpx.AsyncClient | None = None,
        max_response_bytes: int = _DEFAULT_MAX_RESPONSE_BYTES,
    ) -> None:
        if max_response_bytes <= 0:
            raise ConfigurationError("Provider maximum response size must be positive")
        self._base_url = _validate_base_url(base_url)
        self._max_response_bytes = max_response_bytes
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
            async with self._client.stream(
                "POST",
                f"{self._base_url}{path}",
                json=payload,
                headers=headers,
                follow_redirects=False,
            ) as response:
                self._raise_for_status(response)
                content_length = response.headers.get("content-length")
                if content_length is not None:
                    try:
                        if int(content_length) > self._max_response_bytes:
                            raise ProviderResponseTooLargeError(
                                f"{self.name} response exceeded the configured size limit"
                            )
                    except ValueError as exc:
                        raise ProviderResponseError(
                            f"{self.name} returned an invalid Content-Length"
                        ) from exc

                body = bytearray()
                async for chunk in response.aiter_bytes():
                    if len(body) + len(chunk) > self._max_response_bytes:
                        raise ProviderResponseTooLargeError(
                            f"{self.name} response exceeded the configured size limit"
                        )
                    body.extend(chunk)
        except httpx.DecodingError as exc:
            raise ProviderResponseError(
                f"{self.name} returned invalid response encoding"
            ) from exc
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(f"{self.name} request timed out") from exc
        except httpx.RequestError as exc:
            raise ProviderUnavailableError(f"{self.name} could not be reached") from exc

        try:
            return json.loads(body)
        except (UnicodeDecodeError, ValueError) as exc:
            raise ProviderResponseError(f"{self.name} returned invalid JSON") from exc

    async def post_stream_lines(
        self,
        path: str,
        payload: dict[str, object],
        *,
        headers: dict[str, str] | None = None,
    ) -> AsyncGenerator[str]:
        try:
            async with self._client.stream(
                "POST",
                f"{self._base_url}{path}",
                json=payload,
                headers=headers,
                follow_redirects=False,
            ) as response:
                self._raise_for_status(response)
                content_length = response.headers.get("content-length")
                if content_length is not None:
                    try:
                        if int(content_length) > self._max_response_bytes:
                            raise ProviderResponseTooLargeError(
                                f"{self.name} response exceeded the configured size limit"
                            )
                    except ValueError as exc:
                        raise ProviderResponseError(
                            f"{self.name} returned an invalid Content-Length"
                        ) from exc

                buffered = bytearray()
                total_bytes = 0
                async for chunk in response.aiter_bytes():
                    total_bytes += len(chunk)
                    if total_bytes > self._max_response_bytes:
                        raise ProviderResponseTooLargeError(
                            f"{self.name} response exceeded the configured size limit"
                        )
                    buffered.extend(chunk)
                    while b"\n" in buffered:
                        line, _, remainder = buffered.partition(b"\n")
                        buffered = bytearray(remainder)
                        try:
                            yield line.rstrip(b"\r").decode("utf-8")
                        except UnicodeDecodeError as exc:
                            raise ProviderResponseError(
                                f"{self.name} returned invalid streaming text"
                            ) from exc
                if buffered:
                    try:
                        yield buffered.rstrip(b"\r").decode("utf-8")
                    except UnicodeDecodeError as exc:
                        raise ProviderResponseError(
                            f"{self.name} returned invalid streaming text"
                        ) from exc
        except httpx.DecodingError as exc:
            raise ProviderResponseError(
                f"{self.name} returned invalid streaming encoding"
            ) from exc
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(f"{self.name} request timed out") from exc
        except httpx.RequestError as exc:
            raise ProviderUnavailableError(f"{self.name} could not be reached") from exc

    def _raise_for_status(self, response: httpx.Response) -> None:
        status_code = response.status_code
        if 200 <= status_code < 300:
            return
        if 300 <= status_code < 400:
            raise ProviderError(f"{self.name} redirects are not followed")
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
