import httpx
import pytest
from scripts.validation import NAMES, configure, validate

from lre.config.settings import LRESettings


@pytest.mark.parametrize("name", NAMES)
def test_no_network_unless_enabled(name):
    settings = LRESettings(_env_file=None, gemini_api_key="client-value", gemini_model="demo")
    assert configure(name, settings, live=False, external=True).skip
    if name not in ("ollama", "compatible"):
        assert configure(name, settings, live=True, external=False).skip


@pytest.mark.parametrize("name", ["openai", "anthropic", "gemini"])
def test_missing_credentials(name):
    settings = LRESettings(_env_file=None, **{name + "_api_key": None})
    assert configure(name, settings, live=True, external=True).skip


@pytest.mark.parametrize("name", ["openai", "anthropic", "gemini"])
async def test_registered_external(name):
    settings = LRESettings(
        _env_file=None, **{name + "_api_key": "client-value", name + "_model": "demo"}
    )
    config = configure(name, settings, live=True, external=True)
    assert not config.skip and "client-value" not in repr(config)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(401))
    ) as client:
        result = await validate(config, client)
        assert result.status == "FAILED"
        assert "client-value" not in str(result)


@pytest.mark.parametrize("name", ["ollama", "compatible"])
def test_requires_local_ollama(name):
    settings = LRESettings(
        _env_file=None, ollama_model="model", ollama_base_url="https://example.org"
    )
    with pytest.raises(ValueError):
        configure(name, settings, live=True, external=False)


@pytest.mark.parametrize(
    ("name", "option", "value"),
    [("ollama", "think", False), ("compatible", "reasoning_effort", "none")],
)
async def test_local_reasoning_control(name, option, value):
    import json

    bodies = []

    def handle(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(401)

    config = configure(
        name, LRESettings(_env_file=None, ollama_model="qwen3.5:4b"), live=True, external=False
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        adapter = config.build(client)
        from lre.core.exceptions import ProviderAuthenticationError
        from lre.core.models import GenerateRequest

        request = GenerateRequest.model_validate({"messages": [{"role": "user", "content": "OK"}]})
        with pytest.raises(ProviderAuthenticationError):
            await adapter.generate(request)
        with pytest.raises(ProviderAuthenticationError):
            await anext(adapter.generate_stream(request))
        assert len(bodies) == 2 and all(b[option] == value for b in bodies)


async def test_live_failure_shows_status_without_server_body():
    settings = LRESettings(_env_file=None, gemini_api_key="client-value", gemini_model="demo")
    target = configure("gemini", settings, live=True, external=True)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(402, text="private"))
    ) as client:
        result = await validate(target, client)
    assert "402" in result.detail
    assert "private" not in repr(result)
