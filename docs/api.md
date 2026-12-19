# Standalone API

Start the optional server with `lre-server`. It binds to `127.0.0.1:8000` by
default; interactive API documentation is available at `/docs`.

## Authentication and server configuration

Set `LRE_OLLAMA_MODEL` or `LRE_OPENAI_MODEL` on the server before using
that provider. Each built-in provider accepts only its configured model.
The client must supply `provider` and may omit `model`. The routing fields
`routing_strategy`, `complexity` and `required_capabilities` are SDK-only.
When a token is set, authentication precedes body validation and also covers
`/docs`, `/redoc` and `/openapi.json`. CORS preflight remains available.

Providers, provider URLs, and provider credentials are configured only on the
server. Requests may select a configured provider and model, but cannot provide
provider endpoints, API keys, or other provider configuration.

For a non-loopback bind, set a non-empty `LRE_API_AUTH_TOKEN`. Every API endpoint,
including health, requires the matching `Authorization: Bearer <token>` header.
Never put the token in source control or client-side code.

`LRE_CORS_ALLOWED_ORIGINS` is an allowlist; wildcard origins are rejected. Only
`GET` and `POST` are allowed by the API CORS policy. Request bodies are limited by
`LRE_MAX_REQUEST_BYTES`, and concurrent generation requests are capped by
`LRE_MAX_CONCURRENT_REQUESTS`.

The Standalone API always returns sanitized errors, even when `LRE_DEBUG=true`.
Requests and provider responses are not logged by default.

## Health

`GET /health` returns the application status and configured environment.

## Generate

`POST /generate` accepts a JSON request:

```json
{
  "provider": "ollama",
  "model": "your-configured-model",
  "messages": [
    {"role": "user", "content": "Hello"}
  ],
  "max_tokens": 128
}
```

`provider` and `model` select server-configured options. Other request fields are
defined by the Pydantic schema published in `/openapi.json`; unknown fields such as
`api_key` and `base_url` are rejected.

PowerShell example:

```powershell
$body = @{
    provider = "ollama"
    model = "your-configured-model"
    messages = @(@{ role = "user"; content = "Hello" })
    max_tokens = 128
} | ConvertTo-Json -Depth 5

Invoke-RestMethod `
    -Uri "http://127.0.0.1:8000/generate" `
    -Method Post `
    -ContentType "application/json" `
    -Body $body
```

## Streaming

`POST /generate/stream` returns Server-Sent Events (`text/event-stream`). `chunk`
events carry content and `completed` events carry reported usage. A
sanitized `error` event is sent if generation fails after the stream has started.
Disconnecting the client cancels the stream and closes provider resources.

PowerShell example using the included client:

```powershell
python examples\api_client.py `
    --provider ollama `
    --model your-configured-model `
    --prompt "Hello" `
    --stream
```

For authenticated remote use, provide `LRE_API_AUTH_TOKEN` in the client's
environment. Do not pass credentials as command-line arguments.

## Error responses

- `401`: missing or invalid Bearer token.
- `413`: request body exceeds the configured limit.
- `422`: invalid request; submitted content is not echoed.
- `502`: provider or guardrail request could not be completed.
- `503` when the waiting queue is full or the queue deadline expires.
- `504` when the overall HTTP generation deadline expires before headers.
  A timeout after streaming starts is reported as an SSE error.
- `500`: unexpected internal error; internal details are not returned.

## Provider availability

Set `LRE_CIRCUIT_BREAKER` to a JSON object to enable per-provider circuit
breakers. When a circuit blocks a non-streaming generation, the API returns
HTTP 503. A generation failure after an SSE response starts produces an
`error` event. The caller must check for a terminal `completed` event.
See the [operational guide](operations.md) for policy settings and metrics.
