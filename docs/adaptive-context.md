# Adaptive session context (LRE-025 through LRE-030)

This is an opt-in Python SDK feature. Configure a session on the engine and
pass a ContextPolicy on calls that should retrieve historical evidence.
The standalone HTTP API does not expose stored sessions.

## Minimal example

```python
from lre import ContextManager, ContextPolicy, ReliabilityEngine
from lre.core.models import GenerateRequest, Message, MessageRole

memory = ContextManager(
    lambda messages: sum(len(m.content.encode("utf-8")) + 4 for m in messages),
    additive_tokens=True,
)
memory.create_session("tenant", "shipping")
route = memory.append(
    "tenant", "shipping",
    Message(role=MessageRole.USER, content="The South route uses D17."),
)
mapping = memory.append(
    "tenant", "shipping",
    Message(role=MessageRole.USER, content="D17 is in Londrina. D21 is in Curitiba."),
)
question = "Which city serves the South route?"
policy = ContextPolicy(initial_tokens=32, required_topics=("South route",))
window = memory.retrieve("tenant", "shipping", question, max_tokens=256, policy=policy)
assert {route, mapping} <= set(window.selected_message_ids)
assert window.retrieval and window.retrieval.expanded

async def answer(engine: ReliabilityEngine, provider: str, model: str) -> str:
    request = GenerateRequest(
        provider=provider,
        model=model,
        messages=[Message(role=MessageRole.USER, content=question)],
    )
    response = await engine.generate(
        request, tenant_id="tenant", session_id="shipping",
        context_max_tokens=256, context_policy=policy,
    )
    return response.content
```

Construct the engine using the same memory object via context_manager=memory.
Use the same keyword arguments with generate_stream and close the generator
with contextlib.aclosing if stopping early. A session turn is saved only on
successful completion. Close the engine on shutdown. The example uses a
byte heuristic. Supply an accurate model-specific counter for token budgets.

## Selection and safety

- Retrieval ranks retained history against the latest user question.
  Accent-insensitive lexical matching weights rare terms and breaks ties by
  priority, then recency. A trusted synchronous scorer(query, text) can provide
  custom nonnegative finite scores, including local semantic similarities.
  It runs under the session manager lock. Keep it fast and avoid remote I/O.
- Shared alphanumeric identifiers like D17 link records transitively. Turn
  inference off with infer_links=False when identifiers are ambiguous. Use
  links=((route, mapping),) to explicitly bind record IDs. Missing linked
  endpoints raise ContextError. Only use IDs returned by append for the
  current tenant and session. Host applications must authorize session access.
- Critical records and current messages always have to fit. required_ids
  and required_topics add hard constraints. Each topic requires all of its
  normalized terms in one retained record. The current question cannot
  satisfy those requirements. The default needs one historical match.
  For a conversation that can start without evidence, omit the policy on
  the first turn or explicitly set min_matches=0 when appropriate.
- The initial budget defaults to one quarter of context_max_tokens. A
  policy can request another initial_tokens value, capped at the maximum.
  The selection grows to cover the mandatory records and their dependencies
  before a provider call. allow_expansion=False keeps the initial limit.
  ContextBudgetExceededError means mandatory evidence cannot fit.
  InsufficientContextError means the retrieval criteria were not satisfied.
  Handle both explicitly, for example by asking for clarification.
- Default min_coverage=0.5 covers at least half of up to eight highest
  ranked positive matches. min_query_coverage defaults to 0.3 for strict
  lexical retrieval and zero for custom scorers or min_matches=0. Both
  thresholds are heuristics. Inspect window.retrieval for effective
  budgets, query coverage and quality. A valid selection checks structural
  integrity, not factual truth. Generic terms, contradictions and historical
  model outputs can still mislead retrieval. For authoritative facts use
  explicit trusted IDs or an application-specific evidence policy.
- retrieve previews the request including the current question, without
  storing that question. selected_message_ids lists historical sources only.
  Session calls using context_policy retain records omitted solely for the
  token budget. Configure RetentionPolicy for bounded history. Expiry,
  retention limits and deletion still apply. Legacy compact and session
  generation without the policy may permanently drop records.
- Metrics are lre.context.selected_tokens, lre.context.expansions and
  lre.context.relevance_coverage on the context manager's tracer.
  For labeled offline evaluation use lre.retrieval.grade_answer with a Fact,
  the selected source IDs and an observed answer. This grader uses exact
  case-insensitive comparison and requires the labeled sources.

## Replay the original diary without credentials

```powershell
$env:PYTHONPATH = "src"
python -m scripts.retrieval_replay
```

The replay validates the P4.1.1 fixture, loads 249 unmarked records and asks
one question per window, using a word-based counter. All nine known source
sets were recovered, including 063 and 187 together. The missing insurance
question was blocked. This tests retrieval, not generated answers. It is
not a like-for-like comparison to the earlier ten-question Gemini prompt.
