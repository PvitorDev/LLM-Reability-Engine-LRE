# LLM Reliability Engine

LLM Reliability Engine (LRE) is a Python toolkit for adding reliability controls
between an application and its language-model providers. It provides an Embedded
SDK and an optional Standalone HTTP API around the same asynchronous execution
engine.

The [local Alpha candidate](docs/alpha-validation.md) is `0.2.0a1` and is under active development. It requires
Python 3.12 or newer. CI covers 3.12, 3.13 and 3.14.

## What it provides

- **Provider adapters:** asynchronous generation and streaming for OpenAI-compatible
  APIs, Ollama, Anthropic and Gemini, behind a shared adapter interface.
- **Routing and fallback:** deterministic selection using operator-supplied model
  profiles, capabilities, complexity, configured prices and expected latency.
  Fallback is limited to eligible provider availability, timeout and rate-limit
  failures; invalid requests and authentication failures are not retried.
- **Execution guardrails:** limits for iterations, provider and tool calls, output
  and total tokens, cost and elapsed time; repeated-request detection; cancellation;
  and Pydantic validation of declared tool arguments. LRE validates tool-call
  arguments but does not execute tools or authorize business actions.
- **Context management:** tenant/session-scoped memory, deterministic
  priority-based compaction, explicitly critical items protected by integrity
  hashes, configurable retention and optional SQLite persistence. Failed memory
  integrity checks reject the operation rather than replacing the prior context.
- **Evaluation and benchmarking:** deterministic results are separated from
  optional semantic evaluation, which is labeled non-deterministic and requires an
  injected evaluator. No LLM judge is called automatically. Simulated results stay
  separate from real results.
- **Cost tracking:** costs use configured, versioned `ModelProfile` rates and
  provider-reported usage. Vendor prices and unmeasured performance are not
  hard-coded or invented.
- **Observability:** a tracing protocol with a no-op default and optional
  OpenTelemetry integration. Credentials and prompt/response content are not
  included by default.
- **Optional Standalone API:** health, generation and Server-Sent Events (SSE)
  streaming endpoints, with server-owned provider configuration and security
  controls.

## Install

Install the base Embedded SDK from the repository root:

```powershell
python -m pip install .
```

Install only the optional Standalone API:

```powershell
python -m pip install ".[server]"
```

Install the OpenTelemetry integration when needed:

```powershell
python -m pip install ".[observability]"
```

For development, tests and all optional integrations:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev,server,observability]"
```

`import lre` works with the base package alone. FastAPI and OpenTelemetry are
optional extras; their dependencies are not needed by Embedded applications that
do not use those integrations.

## Embedded SDK quick start

The offline example supplies a small in-process provider and demonstrates both
generation and streaming without network access or credentials:

```powershell
python examples\embedded_mock.py
```

The following complete example shows the Embedded request/response path. The usage
counts are mock data, not measurements from a provider:

```python
import asyncio

from lre import ReliabilityEngine
from lre.core.models import (
    ExecutionStatus,
    GenerateRequest,
    GenerateResponse,
    Message,
    MessageRole,
    Usage,
)
from lre.providers.base import ProviderAdapter


class MockProvider(ProviderAdapter):
    @property
    def name(self) -> str:
        return "mock"

    async def generate(self, request: GenerateRequest) -> GenerateResponse:
        return GenerateResponse(
            content="A response from the in-process mock.",
            provider=self.name,
            model=request.model or "mock-model",
            status=ExecutionStatus.COMPLETED,
            usage=Usage(input_tokens=6, output_tokens=7),
        )


async def main() -> None:
    engine = ReliabilityEngine(providers={"mock": MockProvider()})
    request = GenerateRequest(
        provider="mock",
        model="mock-model",
        messages=[Message(role=MessageRole.USER, content="Say hello.")],
    )
    response = await engine.generate(request)
    print(response.content)
    print(
        f"Usage: input={response.usage.input_tokens}, "
        f"output={response.usage.output_tokens}"
    )


if __name__ == "__main__":
    asyncio.run(main())
```

Replace `MockProvider` with an adapter configured by the host application. The
provider adapter owns communication with its service. Keep API keys and provider
URLs in server-side configuration. See the [SDK integration guide](docs/integration.md)
for the request and response contracts.

## Core imports and errors

The package root exports the common SDK types. Provider and execution exceptions
are imported from `lre.core.exceptions`:

```python
from lre import (
    ContextBudgetExceededError,
    ContextManager,
    ExecutionGuardrails,
    GuardrailPolicy,
    MemoryIntegrityError,
    ModelProfile,
    ModelRouter,
    ReliabilityEngine,
    SQLiteContextStore,
)
from lre.core.exceptions import (
    ExecutionTimeoutError,
    GuardrailViolationError,
    ModelRoutingError,
    ProviderFallbackError,
    ProviderRateLimitError,
    ProviderTimeoutError,
)
```

`ExecutionTimeoutError` is a `GuardrailViolationError`. A routed call may propagate
a timeout/rate-limit error when only one candidate is attempted, or raise
`ProviderFallbackError` after multiple candidates fail. Handle
`MemoryIntegrityError` and `ContextBudgetExceededError` around context operations.

## Standalone API

After installing the `server` extra, set the allowed model for each provider
you intend to use. Set the corresponding API key for OpenAI, Anthropic or
Gemini. Start the local server with the following command.

```powershell
lre-server
```

By default, it listens on `127.0.0.1:8000`.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Health and application status |
| `POST /generate` | Generate a response |
| `POST /generate/stream` | Stream response events as SSE |
| `/docs` | Interactive OpenAPI documentation |
| `/openapi.json` | OpenAPI schema |

Requests can select a provider and model that are configured on the server. They
cannot supply provider URLs, API keys or provider settings. Streaming supports
cancellation on client disconnect and closes provider resources.

See the [Standalone API guide](docs/api.md) for request schemas, authentication,
streaming events, errors and a PowerShell client example.

### Server security defaults

- The default bind address is loopback (`127.0.0.1`). A non-loopback bind requires
  a non-empty `LRE_API_AUTH_TOKEN`; all API endpoints require the matching Bearer
  token.
- CORS uses an explicit origin allowlist. Wildcard origins are rejected; non-loopback
  HTTP origins are rejected in favor of HTTPS.
- Request bodies and concurrent generation requests are bounded.
- Error responses are sanitized even when `LRE_DEBUG=true`.
- Request prompts and provider responses are not logged by default.

Do not expose the server directly to an untrusted network. For remote deployments,
use an HTTPS-terminating reverse proxy and protect the bearer token as a secret.

## Configuration

The Standalone server reads `LRE_`-prefixed environment variables and a local
`.env` file. Copy [`.env.example`](.env.example) as a starting point, then keep
real credentials out of source control.

| Variable | Default | Purpose |
|---|---|---|
| `LRE_APP_NAME` | `LLM Reliability Engine` | Application name |
| `LRE_ENVIRONMENT` | `development` | Environment label |
| `LRE_DEBUG` | `false` | Debug setting; does not expose internal API errors |
| `LRE_HOST` | `127.0.0.1` | Server bind host |
| `LRE_PORT` | `8000` | Server port |
| `LRE_LOG_LEVEL` | `INFO` | Server log level |
| `LRE_API_AUTH_TOKEN` | unset | Bearer token; required for non-loopback bind |
| `LRE_CORS_ALLOWED_ORIGINS` | empty | Explicit HTTP(S) CORS origin allowlist |
| `LRE_OTEL_ENABLED` | `false` | Enable the optional OpenTelemetry adapter |
| `LRE_CIRCUIT_BREAKER` | `null` | JSON policy for transient provider failures |
| `LRE_MAX_REQUEST_BYTES` | `1048576` | Maximum request body size (1 MiB) |
| `LRE_MAX_QUEUED_REQUESTS` | `32` | Waiting requests per worker (0 disables waiting) |
| `LRE_QUEUE_TIMEOUT_SECONDS` | `5` | Maximum admission wait |
| `LRE_REQUEST_TIMEOUT_SECONDS` | `30` | Total HTTP generation deadline including admission |
| `LRE_MAX_CONCURRENT_REQUESTS` | `16` | Maximum concurrent generation requests |
| `LRE_OPENAI_API_KEY` | unset | OpenAI API credential |
| `LRE_OPENAI_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible API base URL |
| `LRE_OPENAI_MODEL` | unset | Allowed model for standalone OpenAI requests |
| `LRE_ANTHROPIC_API_KEY` | unset | Anthropic API credential |
| `LRE_ANTHROPIC_MODEL` | unset | Allowed Anthropic model |
| `LRE_GEMINI_API_KEY` | unset | Gemini API credential |
| `LRE_GEMINI_MODEL` | unset | Allowed Gemini model ID |
| `LRE_OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `LRE_OLLAMA_MODEL` | unset | Allowed model for standalone Ollama requests |
| `LRE_PROVIDER_TIMEOUT_SECONDS` | `30` | Provider request timeout |
| `LRE_PROVIDER_MAX_RESPONSE_BYTES` | `10485760` | Maximum provider response size (10 MiB) |

The Standalone API validates these settings at startup. See
[`.env.example`](.env.example) and the [API guide](docs/api.md) for deployment
details.

## Routing, cost and guardrails

`ModelRouter` selects among enabled profiles available from configured providers.
Each `ModelProfile` includes a `pricing_version`, input and output rates,
`expected_latency_ms`, capabilities and a complexity tier. Cost and latency
strategies rank only on these supplied values; LRE does not ship fixed vendor
prices.

Build a profile and router using values supplied by your own versioned
configuration; capability names must match the request's
`required_capabilities`:

```python
from collections.abc import Mapping

from lre import ModelProfile, ModelRouter, ReliabilityEngine
from lre.core.models import TaskComplexity
from lre.providers.base import ProviderAdapter


def build_routed_engine(
    providers: Mapping[str, ProviderAdapter],
    *,
    provider_name: str,
    model_name: str,
    pricing_version: str,
    input_rate_per_million: float,
    output_rate_per_million: float,
    expected_latency_ms: float,
) -> ReliabilityEngine:
    profile = ModelProfile(
        provider=provider_name,
        model=model_name,
        pricing_version=pricing_version,
        input_cost_per_million=input_rate_per_million,
        output_cost_per_million=output_rate_per_million,
        expected_latency_ms=expected_latency_ms,
        capabilities=frozenset({"chat"}),
        complexity_tier=TaskComplexity.STANDARD,
    )
    router = ModelRouter([profile])
    return ReliabilityEngine(providers=providers, router=router)
```

Guardrails can be shared across several generation calls to enforce aggregate
execution limits:

```python
from collections.abc import Mapping

from lre import (
    ExecutionGuardrails,
    GuardrailPolicy,
    ModelRouter,
    ReliabilityEngine,
)
from lre.core.models import GenerateRequest, GenerateResponse
from lre.providers.base import ProviderAdapter


async def generate_with_limits(
    providers: Mapping[str, ProviderAdapter],
    router: ModelRouter,
    request: GenerateRequest,
) -> GenerateResponse:
    guardrails = ExecutionGuardrails(
        GuardrailPolicy(
            max_iterations=8,
            max_calls=10,
            max_tool_calls=4,
            max_output_tokens=2048,
            max_total_tokens=8000,
            timeout_seconds=20,
        )
    )
    engine = ReliabilityEngine(
        providers=providers,
        router=router,
        guardrails=guardrails,
    )
    return await engine.generate(request, execution=guardrails.begin())
```

The engine reserves input and output before each provider attempt. It reduces
`max_tokens` to the remaining capacity and rejects calls with no room for output.
Supply `ReliabilityEngine(..., input_token_counter=count)` where `count(request)`
returns an integer for the selected model and complete prompt, including chat
framing. Without a counter the token estimate uses UTF-8 content bytes plus three
units per message. This heuristic can overestimate or underestimate actual use.

A financial limit requires a counter and a router with priced profiles. Routed
responses must match the selected provider and model. Set a profile's
`response_aliases` only for equivalent names billed at exactly the same rates.
The engine reconciles reported usage on completion. Missing usage fails a
cost-limited call. Failed attempts retain their reservation for that execution.
The estimates exclude unreported fees. A provider can exceed estimates or omit
usage after streaming content, so enforce hard spending caps at the provider.

## Context and memory

`ContextManager` stores messages by tenant and session, compacts deterministically
according to priority and token budget, and accepts an explicit `critical=True`
flag for items whose integrity must be preserved. Integrity failure rejects
compaction and retains the prior context. A `RetentionPolicy` can limit message
count or age; `SQLiteContextStore` is available for opt-in persistence.

This runnable example uses a word counter only to demonstrate the interface; use a
token counter appropriate for your model in production:

```python
from lre import ContextManager
from lre.core.models import Message, MessageRole


def demo_token_counter(messages: tuple[Message, ...]) -> int:
    return sum(len(message.content.split()) for message in messages)


context = ContextManager(token_counter=demo_token_counter)
context.create_session(tenant_id="tenant-1", session_id="session-1")
context.append(
    "tenant-1",
    "session-1",
    Message(role=MessageRole.USER, content="Keep answers concise."),
    priority=100,
    critical=True,
)
context.append(
    "tenant-1",
    "session-1",
    Message(role=MessageRole.USER, content="Earlier details may be omitted."),
)
window = context.compact("tenant-1", "session-1", max_tokens=3)
messages = context.get_messages("tenant-1", "session-1")
assert window.integrity_verified and messages == window.messages
```

For persistence, pass `store=SQLiteContextStore("context.sqlite3")` when creating
the manager; that database contains conversation data.

Current request messages take priority over stored noncritical history. If they
cannot fit together with critical messages, generation fails before the provider
call. The engine prepares a temporary window and saves the turn in a single
write after generation succeeds. Provider failures leave the previous history
intact. SQLite uses BEGIN IMMEDIATE for writes and releases the database during
generation. A concurrent update invalidates the pending turn and raises
`ContextPersistenceError`. Reload the session before deciding whether to retry.
The provider may already have charged for the completed generation.

Persistent context contains conversation data. Choose its storage location and
access controls accordingly. The context manager logs discard decisions and
reasons, not message content.

## Evaluation and benchmark results

Deterministic evaluation results are kept separate from optional semantic results.
Semantic evaluation is non-deterministic and uses an injected evaluator; LRE does
not make automatic LLM calls as a judge.

Run the local benchmark demonstration:

```powershell
python examples\benchmark_simulated.py
```

It uses an in-process fake provider and marks output as `simulated`. Its duration
is harness runtime, not provider latency; it does not measure real model
performance, loop prevention or context preservation. Cost remains `null` unless
an operator supplies a complete versioned pricing profile. See
[benchmark limitations and pricing inputs](docs/benchmark.md).

## Operational reliability

The [operational guide](docs/operations.md) covers provider circuit breakers,
session quotas and expiration, background cleanup and metrics. The new policies
are opt-in. Existing applications can continue to use the base SDK without
OpenTelemetry.

## OpenTelemetry

Install the optional extra and pass the adapter to the engine:

```powershell
python -m pip install ".[observability]"
```

```python
from collections.abc import Mapping

from lre import ReliabilityEngine
from lre.observability import OpenTelemetryTracer
from lre.providers.base import ProviderAdapter


def build_instrumented_engine(
    providers: Mapping[str, ProviderAdapter],
) -> ReliabilityEngine:
    return ReliabilityEngine(
        providers=providers,
        tracer=OpenTelemetryTracer(),
    )
```

Configure OpenTelemetry providers/exporters using your deployment's SDK before
building the engine. The default engine uses a no-op tracer and does not require
the extra. Trace and metric attributes exclude credentials and content by default;
recording prompt/response attributes requires explicit opt-in.

## Docker Compose

Compose runs the server as a non-root user, publishes the host port on loopback,
uses a read-only container filesystem with resource limits, and reads the API token
from a Docker secret file. Create that secret locally and set
`LRE_API_AUTH_TOKEN_FILE` to its path before starting:

```powershell
$env:LRE_API_AUTH_TOKEN_FILE = (Join-Path (Get-Location) ".secrets\lre_api_auth_token")
$env:LRE_PUBLISHED_PORT = "8000"
docker compose up --build
```

The token file must exist before Compose starts. Do not commit it. The optional
OpenAI credential can be supplied through `LRE_OPENAI_API_KEY`; Ollama use requires
an Ollama service reachable from the container. Container localhost refers to
the container itself. For an external Ollama deployment configure
`LRE_OLLAMA_BASE_URL` with its trusted HTTPS endpoint and set `LRE_OLLAMA_MODEL`. See [`.env.example`](.env.example)
for the Compose variables.

## Development and validation

The CI workflow runs the test suite, Ruff, MyPy, dependency auditing, secret
scanning and package checks. The quality job installs `dev`, `server` and
`observability` extras so tests for optional integrations run. The separate
packaging job verifies that the base installation works without FastAPI or
OpenTelemetry and that the server extra imports correctly.

```powershell
python -m pytest -p no:cacheprovider
python -m ruff check
python -m mypy src
```

Build and check local distribution artifacts without publishing them:

```powershell
python -m build
python -m twine check dist\*
```

## Project layout

```text
src/lre/
  api/             Optional FastAPI application and launcher
  benchmarking/    Benchmark run and comparison contracts
  config/          Server settings
  core/            Engine, request/response models and exceptions
  cost/            Usage and cost accounting
  evaluation/      Deterministic and optional semantic evaluation
  guardrails/      Execution policies and limits
  observability/   Tracing protocol and optional OpenTelemetry adapter
  providers/       Provider interfaces and HTTP adapters
  routing/         Model profiles and deterministic routing
  context.py       Session context and integrity-aware compaction
  context_storage.py
docs/              Installation, API, integration, architecture and benchmark guides
examples/           Offline SDK, API client and simulated benchmark
tests/              Unit, integration and packaging contract tests
```

Additional guides: [installation](docs/installation.md),
[API](docs/api.md), [SDK integration](docs/integration.md),
[architecture](docs/architecture.md), and
[benchmark limitations](docs/benchmark.md).

## License

LRE is licensed under the Apache License 2.0. See [LICENSE](LICENSE).

## Real provider validation

Run the [opt-in provider checks and local benchmark](docs/provider-validation.md) with Ollama. External checks require explicit activation.

## Adaptive session context

[Retrieve related records, require evidence and configure bounded expansion](docs/adaptive-context.md) in the Python SDK.
