import tomllib
from pathlib import Path

import httpx
import pytest

import lre
from lre.api.app import create_app
from lre.core.exceptions import (
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from lre.core.models import GenerateRequest
from lre.providers.ollama import OllamaProvider

ROOT = Path(__file__).resolve().parents[2]


def test_distribution_version():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert lre.__version__ == project["version"] == create_app().version


def test_compose_providers():
    compose = (ROOT / "docker-compose.yml").read_text()
    for provider in ("ANTHROPIC", "GEMINI"):
        for key in ("API_KEY", "MODEL"):
            name = f"LRE_{provider}_{key}"
            assert name + ": " in compose and "${" + name in compose


@pytest.mark.parametrize(
    "status,error",
    [
        (429, ProviderRateLimitError),
        (500, ProviderUnavailableError),
        (503, ProviderUnavailableError),
        (0, ProviderTimeoutError),
    ],
)
async def test_http_recovery(status, error):
    calls = []
    now = [0.0]

    def handle(request):
        calls.append(request.url.path)
        if len(calls) == 1:
            if not status:
                raise httpx.ReadTimeout("timeout")
            return httpx.Response(status)
        return httpx.Response(200, json={"model": "probe", "message": {"content": "OK"}})

    request = GenerateRequest.model_validate(
        {"provider": "ollama", "messages": [{"role": "user", "content": "probe"}]}
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        engine = lre.ReliabilityEngine(
            {"ollama": OllamaProvider(default_model="probe", client=client)},
            circuit_breaker=lre.CircuitBreakerPolicy(
                failure_threshold=1, recovery_timeout_seconds=5
            ),
            clock=lambda: now[0],
        )
        with pytest.raises(error):
            await engine.generate(request)
        with pytest.raises(lre.CircuitOpenError):
            await engine.generate(request)
        assert len(calls) == 1
        now[0] = 6
        for _ in range(2):
            assert (await engine.generate(request)).content == "OK"
        assert len(calls) == 3
