# LLM Reliability Engine

Open-source reliability infrastructure for LLM applications.

LLM Reliability Engine (LRE) sits between applications and LLM providers. It is designed to make executions more predictable, efficient and measurable through model routing, guardrails, context management, evaluation, cost tracking and observability.

> Current development status: Phase 1 (provider adapters and deterministic model routing).

## Implemented

- Modular Python package
- Centralized Pydantic configuration
- Core request and response contracts
- Shared provider interface
- OpenAI and Ollama async adapters
- Deterministic cost/latency model routing with capability and complexity filters
- Controlled fallback for provider timeouts, rate limits and availability failures
- FastAPI application with `/health`
- Structured logging setup
- Specific exception types
- Unit and integration-style tests using mocked HTTP responses

Live calls to OpenAI and Ollama are optional and were not needed to run the test suite. OpenAI requires an API key; Ollama requires a running local server and an installed model.

## Requirements

- Python 3.12+
- pip

## Installation

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## Run locally

```powershell
python -m uvicorn lre.api.app:app --reload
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
| `LRE_DEBUG` | `false` | Enables FastAPI debug mode |
| `LRE_HOST` | `127.0.0.1` | Local server host |
| `LRE_PORT` | `8000` | Local server port |
| `LRE_LOG_LEVEL` | `INFO` | Logging level |
| `LRE_OPENAI_API_KEY` | unset | Optional OpenAI API key |
| `LRE_OPENAI_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible API base URL |
| `LRE_OPENAI_MODEL` | unset | Optional default OpenAI model |
| `LRE_OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `LRE_OLLAMA_MODEL` | unset | Optional default Ollama model |
| `LRE_PROVIDER_TIMEOUT_SECONDS` | `30` | HTTP timeout for provider requests |

You can copy [`.env.example`](.env.example) to `.env` and fill in the provider values you use. Never commit `.env` or real credentials.

Example:

```powershell
$env:LRE_ENVIRONMENT="development"
$env:LRE_LOG_LEVEL="DEBUG"
python -m uvicorn lre.api.app:app --reload
```

## Project structure

```text
src/lre/
├── api/             # FastAPI application
├── config/          # Centralized settings
├── core/            # Contracts and execution coordination
├── providers/       # OpenAI, Ollama and provider interface
└── routing/         # Model profiles and deterministic routing

tests/
├── unit/            # Contracts, providers, routing and engine
└── integration/     # API health endpoint
```

## Development

Run tests:

```powershell
python -m pytest
```

Run lint and type checks:

```powershell
python -m ruff check .
python -m mypy src tests
```

## Architecture

The project uses a modular monolith:

- `core` defines and coordinates the main contracts.
- `providers` isolates provider-specific HTTP protocols behind a shared interface.
- `routing` selects only configured, enabled models that meet the request constraints.
- `api` exposes transport concerns only.
- `config` owns environment configuration.
- Provider prices and expected latency are supplied through `ModelProfile`; no vendor prices or measured latency are hard-coded. Cost ranking currently orders by the configured sum of input and output rates.
- Fallback is limited to timeout, rate-limit and provider-availability errors. Authentication and request/response validation errors are not retried on another model.

Detailed product and phase requirements are documented in [docs.md](docs.md).

## Public health response

```json
{
  "status": "ok",
  "app_name": "LLM Reliability Engine",
  "environment": "development"
}
```

## License

License not yet selected for publication.
