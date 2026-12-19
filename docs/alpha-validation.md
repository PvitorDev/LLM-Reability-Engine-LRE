# P4 validation for 0.2.0a1

Local candidate, Windows. The recommended entry point for integrating a Python
application is the embedded ReliabilityEngine. The standalone API exposes
configured providers, generation and streaming. Use the SDK for custom routing,
session retrieval and policy composition.

## Evidence

- [Live validation](provider-validation.md) covers local Ollama and its OpenAI-compatible endpoint. Three local checks passed with qwen3.5:4b. Both endpoints use the same runtime. [Gemini](gemini-10k.md) was exercised in a previous run. Official OpenAI and Anthropic have contract coverage only.
- [Context quality](context-quality.md) documents failure cases. [Adaptive replay](adaptive-context.md) recovered 9/9 expected source sets and blocked the missing fact. This fixture does not establish accuracy on unseen text or prevent hallucinations.
- [Load data](evidence/p4-load.json) uses in-process ASGI and a synthetic provider sleeping 5 ms. Across six concurrency levels, 1,550 requests succeeded. At 100 concurrent clients, 500 succeeded with p95 96.44 ms, p99 102.16 ms and 551.5 successful requests/s. These figures exclude network and model inference. The paired SDK median difference ranged from 0.072 to 0.170 ms over 100 to 4,000 whitespace units. These are synthetic inputs.
- Under overload (25 ms delay, 16 active, 32 queued) 144 succeeded and 156 received HTTP 503 across three waves of 100. No calls remained active and a subsequent request succeeded. Latency percentiles cover successes only.
- With a single app, 2,000 requests in ten batches retained 24,092 to 37,962 traced Python bytes after collection. Recreating the app each batch showed growth from 27,361 to 82,838 bytes in five batches. Reuse the app and client. This short probe excludes native allocations and cannot rule out leaks.
- Injected 429, 500, 503 and read timeout faults opened the circuit. An immediate retry never reached the provider. After a simulated cooldown the next two calls succeeded.
- Installed wheel on loopback with a local HTTP stub passed bearer rejection, authenticated health, generation and completed SSE. Base sdist passed the embedded contract without FastAPI. Compose configuration parsed. Docker runtime remains unverified locally.
- The pinned dependency audit reported no known vulnerabilities. The CI fingerprint list covers reviewed payload/script hashes, Gemini response metadata, the embedded replay and a local Ollama placeholder. Review any new scan finding before changing the list.

## Reproduce from checkout in PowerShell

Use Python 3.12–3.14 in a fresh environment. The live command needs a running
Ollama with the selected model. External providers require separate opt-in.
The load report uses exclusive creation. Choose a fresh filename for each run.

```powershell
python -m pip install -c constraints.txt -e ".[dev,server,observability]"
python -m pytest -q
ruff check
mypy src scripts
python examples/embedded_mock.py
python -m scripts.retrieval_replay
python -m scripts.release_load --report "validation-load-$(Get-Date -Format yyyyMMddHHmmss).json"
$env:LRE_OLLAMA_MODEL = "qwen3.5:4b"
python -m pytest tests/live --live -q
python -m build --outdir dist/p4
python -m twine check --strict "dist/p4/*"
```

For the HTTP check, install the wheel with the server extra in a clean environment
and run `python -I tests/packaging/http_smoke.py`. CI runs this check on the installed wheel.
Before a stable release, verify the container, exercise external providers with
fresh credentials, evaluate retrieval on independent data and run a longer soak.
