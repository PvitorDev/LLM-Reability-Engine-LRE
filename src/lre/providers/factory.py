from lre.config.settings import LRESettings, get_settings
from lre.providers.anthropic import AnthropicProvider
from lre.providers.base import ProviderAdapter
from lre.providers.gemini import GeminiProvider
from lre.providers.ollama import OllamaProvider
from lre.providers.openai import OpenAIProvider


def create_providers(settings: LRESettings | None = None) -> dict[str, ProviderAdapter]:
    configured = settings or get_settings()
    providers: dict[str, ProviderAdapter] = {
        "ollama": OllamaProvider(
            base_url=configured.ollama_base_url,
            default_model=configured.ollama_model or None,
            timeout=configured.provider_timeout_seconds,
            max_response_bytes=configured.provider_max_response_bytes,
        )
    }

    api_key = configured.openai_api_key
    if api_key is not None and api_key.get_secret_value().strip():
        providers["openai"] = OpenAIProvider(
            api_key=api_key,
            base_url=configured.openai_base_url,
            default_model=configured.openai_model or None,
            timeout=configured.provider_timeout_seconds,
            max_response_bytes=configured.provider_max_response_bytes,
        )

    for adapter, key, model in (
        (AnthropicProvider, configured.anthropic_api_key, configured.anthropic_model),
        (GeminiProvider, configured.gemini_api_key, configured.gemini_model),
    ):
        if key and key.get_secret_value().strip():
            providers[adapter.name] = adapter(
                api_key=key,
                default_model=model or None,
                timeout=configured.provider_timeout_seconds,
                max_response_bytes=configured.provider_max_response_bytes,
            )
    return providers
