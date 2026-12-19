import pytest
from fastapi import HTTPException

from lre.api.schemas import ApiGenerateRequest
from lre.config.settings import LRESettings
from lre.providers import create_providers


@pytest.mark.parametrize("name", ["anthropic", "gemini"])
async def test_registration(monkeypatch, name):
    prefix = "LRE_" + name.upper()
    monkeypatch.setenv(prefix + "_API_KEY", "client-value")
    monkeypatch.setenv(prefix + "_MODEL", "demo")
    settings = LRESettings(_env_file=None)
    assert "client-value" not in repr(settings)
    providers = create_providers(settings)
    try:
        assert providers[name].name == name
        request = ApiGenerateRequest.model_validate(
            {"provider": name, "messages": [{"role": "user", "content": "Hi"}]}
        )
        assert request.resolve(settings).model == "demo"
        with pytest.raises(HTTPException):
            request.model_copy(update={"model": "other"}).resolve(settings)
    finally:
        for provider in providers.values():
            await provider.aclose()
    monkeypatch.setenv(prefix + "_API_KEY", "  ")
    providers = create_providers(LRESettings(_env_file=None))
    try:
        assert name not in providers
    finally:
        for provider in providers.values():
            await provider.aclose()
