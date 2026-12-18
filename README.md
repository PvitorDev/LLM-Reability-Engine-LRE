# LLM Reliability Engine

Open-source reliability infrastructure for LLM applications.

LLM Reliability Engine (LRE) sits between applications and LLM providers. It is designed to make executions more predictable, efficient and measurable through model routing, guardrails, context management, evaluation, cost tracking and observability.

> Current development status: Phases 3 and 4 are complete. Phase 5 is in progress.

## Implemented

- Modular Python package
- Centralized Pydantic configuration
- Core request and response contracts
- Shared provider interface
- OpenAI and Ollama async adapters
- Deterministic cost/latency model routing with capability and complexity filters
- Controlled fallback for provider timeouts, rate limits and availability failures
- Execution limits for iterations, provider/tool calls, tokens, cost and elapsed time
- Repeated-request detection, explicit interruption and Pydantic tool-argument validation
- Context sessions integrated with the engine, deterministic priority-based compaction, critical-message integrity checks, configurable retention, and opt-in SQLite persistence
- Optional FastAPI Standalone API with health, generation, and SSE streaming endpoints
- Asynchronous streaming support for OpenAI and Ollama providers
- Structured logging setup
- Specific exception types
- Unit and integration-style tests using mocked HTTP responses

Live calls to OpenAI and Ollama are optional and were not needed to run the test suite. OpenAI requires an API key; Ollama requires a running local server and an installed model.

## Requirements

- Python 3.13+ (Python 3.12 and earlier are not supported)
- pip

## Installation

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev,server]"
```

For the Embedded SDK only, install the base package with `python -m pip install .`.
Install the Standalone API with `python -m pip install ".[server]"`; development
tools are available through `python -m pip install ".[dev]"`.

## Run locally

```powershell
lre-server
```

Open:

- API: http://127.0.0.1:8000
- Health check: http://127.0.0.1:8000/health
- OpenAPI: http://127.0.0.1:8000/docs

## Configuration

Environment variables are loaded once through `LRESettings`.

| Variable | Default | Description |
|---|---:|---|
| `LRE_APP_NAME` | `LLM Reliability Engine` | Application name |
| `LRE_ENVIRONMENT` | `development` | Runtime environment |
| `LRE_DEBUG` | `false` | API errors remain sanitized regardless of this setting |
| `LRE_HOST` | `127.0.0.1` | Local server host |
| `LRE_PORT` | `8000` | Local server port |
| `LRE_LOG_LEVEL` | `INFO` | Logging level |
| `LRE_API_AUTH_TOKEN` | unset | Required for non-loopback binds; Bearer token for all endpoints |
| `LRE_CORS_ALLOWED_ORIGINS` | empty | Explicit CORS origin allowlist; `*` is rejected |
| `LRE_MAX_REQUEST_BYTES` | `1048576` | Maximum request body size (1 MiB) |
| `LRE_MAX_CONCURRENT_REQUESTS` | `16` | Maximum simultaneous generation requests |
| `LRE_OPENAI_API_KEY` | unset | Optional OpenAI API key |
| `LRE_OPENAI_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible API base URL |
| `LRE_OPENAI_MODEL` | unset | Optional default OpenAI model |
| `LRE_OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `LRE_OLLAMA_MODEL` | unset | Optional default Ollama model |
| `LRE_PROVIDER_TIMEOUT_SECONDS` | `30` | HTTP timeout for provider requests |
| `LRE_PROVIDER_MAX_RESPONSE_BYTES` | `10485760` | Maximum provider response size (10 MiB) |

You can copy [`.env.example`](.env.example) to `.env` and fill in the provider values you use. Never commit `.env` or real credentials.
The Standalone API always sanitizes errors; `LRE_DEBUG` does not enable traceback
responses. See [the API guide](docs/api.md) before using a non-loopback bind.

Example:

```powershell
$env:LRE_ENVIRONMENT="development"
$env:LRE_LOG_LEVEL="DEBUG"
lre-server
```

### Generate and stream

The API provides `GET /health`, `POST /generate`, and `POST /generate/stream`.
Request fields select a configured provider/model; clients cannot send API keys or
provider URLs. See [docs/api.md](docs/api.md) for typed request/response shapes,
authentication, and streaming examples.

## Project structure

```text
src/lre/
├── api/             # FastAPI application
├── config/          # Centralized settings
├── core/            # Contracts and execution coordination
├── context.py       # Session-scoped context and memory
├── providers/       # OpenAI, Ollama and provider interface
└── routing/         # Model profiles and deterministic routing

docs/                 # Public installation, API, integration and architecture guides
examples/             # Offline Embedded SDK and Standalone API examples
tests/
├── unit/            # Contracts, providers, context, routing and engine
├── integration/     # API health endpoint
└── packaging/       # Optional dependency contracts
```

## Development

Run tests:

```powershell
python -m pytest
```

Run lint and type checks:

```powershell
python -m ruff check .
python -m mypy src
```

## Execution guardrails

Guardrails are configured when creating the engine. A `GuardrailExecution` can be
shared across several `generate` calls to enforce aggregate limits and detect repeated
requests within one logical execution:

```python
from lre import ExecutionGuardrails, GuardrailPolicy, ReliabilityEngine

guardrails = ExecutionGuardrails(
    GuardrailPolicy(
        max_iterations=8,
        max_calls=10,
        max_tool_calls=4,
        max_output_tokens=2048,
        max_total_tokens=8000,
        max_cost_usd=0.05,
        timeout_seconds=20,
    )
)
engine = ReliabilityEngine(providers, router=router, guardrails=guardrails)
execution = guardrails.begin()
response = await engine.generate(request, execution=execution)
```

Cost limits require a matching `ModelProfile` with configured input/output rates and
provider responses with usage data. Tool calls can be structurally validated against
declared Pydantic argument models; this does not execute tools or grant business
authorization. Each `generate` call creates an isolated execution automatically when
an execution is not supplied.

Token and cost limits are checked against usage reported by the provider after the
call. There is no pre-call input-token ceiling: reliable input estimates depend on
provider/model-specific tokenization, which the current provider contract does not
expose.

## Architecture

The project uses a modular monolith:

- `core` defines and coordinates the main contracts.
- `providers` isolates provider-specific HTTP protocols behind a shared interface.
- `routing` selects only configured, enabled models that meet the request constraints.
- `api` exposes transport concerns only.
- `config` owns environment configuration.
- Provider prices and expected latency are supplied through `ModelProfile`; no vendor prices or measured latency are hard-coded. Cost ranking currently orders by the configured sum of input and output rates.
- Fallback is limited to timeout, rate-limit and provider-availability errors. Authentication and request/response validation errors are not retried on another model.

See the [installation guide](docs/installation.md), [API guide](docs/api.md),
[SDK integration guide](docs/integration.md), [architecture overview](docs/architecture.md),
and [benchmark limitations](docs/benchmark.md).

## Public health response

```json
{
  "status": "ok",
  "app_name": "LLM Reliability Engine",
  "environment": "development"
}
```

## License

This project is licensed under the Apache License 2.0.

See the [LICENSE](LICENSE) file for details.
