import json

from lre.providers import OllamaProvider, OpenAIProvider

from .contract import ProviderContract, sse


class TestOpenAI(ProviderContract):
    adapter = OpenAIProvider
    response = {
        "model": "demo",
        "choices": [{"message": {"content": "Hi"}}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2},
    }
    stream = sse({**response, "choices": [{"delta": {"content": "Hi"}}]}) + "data: [DONE]\n\n"


class TestOllama(ProviderContract):
    adapter = OllamaProvider
    options = {}
    response = {
        "model": "demo",
        "message": {"content": "Hi"},
        "prompt_eval_count": 3,
        "eval_count": 2,
    }
    stream = (
        json.dumps(response) + "\n" + json.dumps({**response, "message": None, "done": True}) + "\n"
    )


class TestOpenAICompatible(TestOpenAI):
    options = {"api_key": "client-value", "base_url": "https://compatible.example/v1"}
