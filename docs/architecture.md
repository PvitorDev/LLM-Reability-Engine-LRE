# Architecture

LRE is a modular monolith with an Embedded SDK and an optional Standalone API.

- `core` defines typed generation contracts, guardrails, streaming, and execution.
- `providers` adapts OpenAI-compatible and Ollama HTTP protocols.
- `routing` selects among server-configured model profiles.
- `context` manages session-scoped memory and deterministic compaction.
- `api` exposes FastAPI endpoints and owns provider lifecycle in its lifespan.
- `config` loads server-side settings from environment variables.

The API request schema does not accept provider URLs or credentials. Remote binds
require Bearer authentication. API errors are sanitized, CORS uses an explicit
allowlist, and request/concurrency limits are configured on the server.

Model prices are supplied through versioned `ModelProfile` configuration. The
project does not hard-code vendor prices or claim unmeasured benchmark results.
Tracing uses the core protocol and is no-op by default unless an implementation is
provided.

## Context counting

The default counter receives each candidate window in chronological order.
For counters that sum independent message costs and return zero on empty input,
pass `additive_tokens=True` to `ContextManager`. This mode counts each message
once during selection. Keep the default for model-specific chat templates,
shared overhead or counters that depend on neighboring messages.
