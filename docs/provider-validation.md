# Real provider validation

Run from the repository root with the development and server extras installed.
The normal test suite skips live tests. No API key is needed for local tests.

## Local PowerShell demo

Start Ollama and choose an installed local text model with an explicit tag.
The following commands use the same local model through two protocols.

```powershell
$env:PYTHONPATH = "src"
$env:LRE_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
$env:LRE_OLLAMA_MODEL = "qwen3.5:4b"
python -m pytest tests/live --live -v
python -m scripts.validate_providers --demo --rounds 4 --messages 12
```

Use --report validation-run.json to export structured metrics. Choose a
new filename for each run. Files matching validation-*.json are ignored.
The CLI returns 0 on success, 1 on failure and 2 for invalid configuration
or when nothing ran. Set NO_COLOR for plain text output.

Ollama uses /api/chat. The compatible adapter uses /v1/chat/completions
on the same loopback host. This does not validate OpenAI's hosted service.
The local tests request think=false or reasoning_effort=none to limit
reasoning on compatible models. Normal adapter defaults are unchanged.
Use an installed local model only. Ensure Ollama is not forwarding calls
to a remote inference service.

## Credentials and external calls

Use environment variables or a private .env in the repository root.
Never attach credentials or raw HTTP traces to reports. Both a key and
model ID are required. Validate each remote separately to control cost.

| Selector | Key | Model |
|---|---|---|
| gemini | LRE_GEMINI_API_KEY | LRE_GEMINI_MODEL |
| anthropic | LRE_ANTHROPIC_API_KEY | LRE_ANTHROPIC_MODEL |
| openai | LRE_OPENAI_API_KEY | LRE_OPENAI_MODEL |

```powershell
python -m pytest tests/live --live --external --provider gemini -v
python -m scripts.validate_providers --external --provider openai
python -m scripts.validate_providers --external --provider anthropic
```

Each command issues up to two requests per selected remote with a short
synthetic prompt and a 96-token output limit. No automatic retries.
Without a selector --external opts in to every configured remote.
Use text models supporting the adapter's request fields, including
max_tokens for OpenAI Chat Completions. Gemini takes a bare model ID.
The validation tool targets official endpoints and ignores proxy environment
variables. Hosts can charge for accepted calls even if a test later fails.
No live external pricing or invoice reconciliation is performed.

Skipped means credentials, model or authorization were absent. Failed
means a configured check did not complete. Authentication alone does not
count as success. Both generation paths must return non-empty text and
input/output usage. A completed stream must contain exactly one terminal event.

## Method

The local pytest checks also close a stream after one chunk, verify a
session turn, compare reported usage against the execution ledger, and
check a zero local API rate. Electricity and hardware costs are excluded.

The CLI demo first rejects an oversized request, injects a controlled
unavailable adapter, then checks recovery via real Ollama. The next
request must bypass the open circuit. The failure is simulated.

The benchmark warms both prompts and alternates trial order. Use 1 to
10 rounds and even histories of 6 to 64 messages. Keep Ollama idle during
measurement. The three paths are:

1. Direct streaming HTTP to Ollama.
2. Same payload through LRE with routing, guardrails, metrics and usage tracking.
3. LRE with the same synthetic history compacted to four messages.

A word-count heuristic sets the compaction budget. Actual token savings use
Ollama prompt_eval_count. A critical system instruction contains a code.
Recall measures that single fact only. Compact timing includes selection,
excluding synthetic history creation. TTFT measures time to first nonempty
text. Throughput divides output tokens by end-to-end seconds. Py KiB is
the peak of traced Python allocations during each stream, excluding model
memory, GPU memory and history preparation. Tracing affects timings.
Latency deltas include provider noise and prompt caching. They do not
isolate engine CPU time. Compare medians over repeated rounds.

## Local evidence

On Windows with qwen3.5:4b, four rounds and twelve synthetic messages,
direct and LRE used 132 input tokens each. Compact used 60. Recall passed
12 of 12 measurements. The median LRE minus direct delta was +1.85 ms.
These measurements describe one machine and workload.

| Integration | Live evidence |
|---|---|
| Ollama | Generation, streaming, session and recovery passed |
| OpenAI-compatible via Ollama | Generation and streaming passed |
| Gemini | Generation and streaming passed on gemini-3.1-flash-lite. The 2.5 Flash-Lite retry returned HTTP 404. |
| Hosted OpenAI | Awaiting credentials |
| Anthropic | Awaiting credentials |
