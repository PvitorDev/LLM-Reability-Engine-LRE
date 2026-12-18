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
