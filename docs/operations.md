# Operational reliability

## Embedded SDK

The following factory expects provider adapters configured by the host.
Install the observability extra and initialize your OpenTelemetry providers
and exporters before constructing the tracer. Omit the tracer arguments to run
without telemetry.

```python
from lre import CircuitBreakerPolicy, ContextManager, ReliabilityEngine, SessionPolicy
from lre.observability import OpenTelemetryTracer


def build_engine(providers, token_counter):
    tracer = OpenTelemetryTracer()
    context = ContextManager(
        token_counter,
        tracer=tracer,
        session_policy=SessionPolicy(
            max_sessions=10000,
            max_sessions_per_tenant=100,
            idle_timeout_seconds=3600,
            cleanup_interval_seconds=300,
        ),
    )
    engine = ReliabilityEngine(
        providers,
        context_manager=context,
        tracer=tracer,
        circuit_breaker=CircuitBreakerPolicy(
            failure_threshold=5,
            recovery_timeout_seconds=60,
            half_open_max_calls=2,
        ),
    )
    return engine, context
```

### Session lifecycle

Session policies apply to the SDK's in-memory and SQLite context managers.
The standalone API does not expose session storage. Keep tenant and session
identities under host control. A message retention policy is independent of
the session idle timeout.

- Limits are optional. Creation first purges expired sessions and raises
  `SessionLimitError` at capacity. It does not evict a live tenant to make room.
- Reads and writes refresh activity. Expired sessions are inaccessible even
  before physical removal. Run `context.cleanup_sessions()` for an explicit
  sweep. The return value counts removed sessions.
- Periodic cleanup needs both an idle timeout and a cleanup interval. The engine
  starts it on the first session generation. For a standalone manager call
  `context.start_cleanup()` inside a running event loop. Use one event loop per
  manager. Always await `engine.aclose()` or `context.aclose()` at shutdown.
- Passing `store=SQLiteContextStore(path)` enables persistent sessions.
  Back up existing databases before enabling policies. Initialization adds
  activity metadata and a lease table. Previously untracked sessions receive
  the activation time as their last activity. Use the same policy and a
  synchronized clock across workers sharing a database.
- In-flight turns are protected from idle cleanup. SQLite uses separate leases
  limited by the execution timeout so an interrupted process cannot retain a
  session indefinitely. Concurrent modifications still use revision checks.

### Provider recovery

Circuit breakers are disabled by default and scoped to each engine and
adapter name. Give independent providers distinct stable names. All models
using the same provider share its state. Each API worker has its own breakers.

Availability failures, provider timeouts and provider rate limits count toward
the threshold. Success resets the count. Authentication, configuration, client
cancellation and request validation do not count. Open circuits reject calls
before budget reservation. After the cooldown, the next requests probe the
provider up to the configured concurrency limit. A failed probe reopens the
circuit. Successful recovery closes it when outstanding probes finish.

The SDK raises `CircuitOpenError`, a subtype of `ProviderUnavailableError`,
when a direct call is blocked. A configured router can try eligible alternatives.
No new provider is tried after a stream has emitted content.

### Standalone settings

```powershell
$env:LRE_CIRCUIT_BREAKER = '{"failure_threshold":5,"recovery_timeout_seconds":60,"half_open_max_calls":2}'
$env:LRE_OTEL_ENABLED = "true"
lre-server
```

For Compose set `LRE_OTEL_ENABLED=true` before building and rebuild the image
when changing the setting. The adapter uses the host's configured SDK and
does not configure an exporter or send data to a default endpoint.

### Metrics

| Instrument | Meaning |
|---|---|
| `lre.requests.active` | In-flight engine generations by operation |
| `lre.queue.depth`, `lre.queue.wait.duration` | Waiting HTTP requests and their wait in seconds |
| `lre.requests.rejected` | Queue full or admission timeout |
| `lre.provider.latency`, `lre.provider.failures` | Adapter duration in seconds and exceptions by provider |
| `lre.fallback.count` | Fallback calls actually attempted |
| `lre.tokens.consumed` | Reported tokens by direction |
| `lre.cost.estimated` | Estimated USD for priced calls with complete usage |
| `lre.guardrails.blocked` | Guardrail violations propagated by generation |
| `lre.sessions.active` | Stored sessions at the latest manager update or cleanup |
| `lre.sessions.expired`, `lre.sessions.discarded`, `lre.sessions.rejected` | Idle removals, explicit deletions and capacity refusals |
| `lre.circuit_breaker.transitions` | State changes by provider and target state |

Stream durations include the time spent waiting for the consumer. Missing usage
is not estimated. Metrics exclude prompts, responses, tenant and session IDs.
Use non-sensitive provider names. Each tracer retains at most 32 provider
labels of up to 64 characters and groups remaining names under `other`.
