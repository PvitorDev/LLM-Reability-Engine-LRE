# SDK integration

The Embedded SDK and Standalone API use the same `ReliabilityEngine`. Embedded
applications construct the engine with server-owned provider adapters; the
Standalone API constructs it from `LRESettings` during application lifespan.

## Embedded generation

The offline [`examples/embedded_mock.py`](../examples/embedded_mock.py) contains a
minimal `ProviderAdapter` and shows both `generate()` and `generate_stream()`.
Replace its demo provider with an adapter configured by the host application. Keep
API keys and provider URLs in server-side configuration.

```python
from lre import ReliabilityEngine
from lre.core.models import GenerateRequest, Message, MessageRole

engine = ReliabilityEngine({"provider-name": configured_provider})
request = GenerateRequest(
    provider="provider-name",
    model="configured-model",
    messages=[Message(role=MessageRole.USER, content="Hello")],
)
response = await engine.generate(request)
```

For incremental output, iterate `engine.generate_stream(request)` asynchronously.
The final event contains provider usage when the provider reports it.

## Standalone integration

Use the HTTP endpoints and request shapes described in
[`api.md`](api.md). Client requests select a provider/model only; all endpoint
addresses and credentials remain configured on the server.

## Estimated cost routing

With a configured ModelRouter, select the strategy on an SDK request.

```python
from lre.core.models import GenerateRequest, RoutingStrategy

request = GenerateRequest(
    messages=messages,
    routing_strategy=RoutingStrategy.ESTIMATED_COST,
    max_tokens=500,
)
response = await engine.generate(request)
```

For each eligible model the engine prices the prepared input and requested
output using the profile's two rates per million tokens. It prefers models
that fit the full output budget and breaks price ties by latency, provider
and model. Open circuits are skipped until recovery probes are available.
Both generation paths record the estimate and pricing version in the routing
decision. The estimate uses the requested limit before any further budget
caps. Usage accounting uses the provider's reported tokens.

Supply a model-aware input_token_counter to ReliabilityEngine for accurate
estimates. Without one the SDK approximates input using UTF-8 bytes plus
three per message. A financial guardrail requires an explicit counter.
The default COST strategy continues to compare the sum of unit rates.

## Anthropic and Gemini

Use AnthropicProvider or GeminiProvider from lre.providers with api_key and
default_model. Both implement generate and generate_stream over HTTPX.
For settings-based registration, set LRE_ANTHROPIC_API_KEY and
LRE_ANTHROPIC_MODEL or LRE_GEMINI_API_KEY and LRE_GEMINI_MODEL. Keep keys
on the server. Use a bare Gemini model ID without the models/ prefix.
The API accepts the configured model only.

These adapters support text conversations with optional leading system
instructions. Tool messages and interleaved system messages are rejected.
Set max_tokens explicitly when calling Anthropic directly. The adapter
defaults to 1024 when the request omits it. Configure response aliases in
pricing profiles when the service returns a different versioned model ID.
