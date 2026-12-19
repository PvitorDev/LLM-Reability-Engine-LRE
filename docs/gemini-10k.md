# Gemini 10K audit

[Download the recorded evidence](evidence/validation-gemini-10k.json)

SHA-256: `6ac208399afece9cfebe455b0a9282904442c0f6763229762706b44a6959a233`

From the repository root with the SDK installed, replay with no network access.

```powershell
$env:PYTHONPATH = "src"
python -m scripts.gemini_audit --replay docs/evidence/validation-gemini-10k.json
Get-FileHash docs/evidence/validation-gemini-10k.json -Algorithm SHA256
```

Run a **new external experiment** only with an authorized account and available
quota. It can incur charges. Use a new output filename. The script uses
LRE_GEMINI_API_KEY or a hidden prompt. Do not record credential entry.

```powershell
python -m scripts.gemini_audit --live validation-new.json --rounds 4
```

## Protocol

The source is 213 synthetic ticket/response pairs plus a final question.
The first ticket contains repeated padding to hit 10,000 prompt tokens.
Three user facts and their acknowledgments are explicitly pinned at known
positions, as is the question. No semantic retrieval or automatic fact
selection is tested. ContextManager uses a 500-unit word heuristic, then
orphan replies are dropped. The provider reported 535 tokens after selection.
The complete inputs, selected contents and expected response are inspectable.
The direct baseline streams REST without the SDK. LRE streams the same
model with temperature zero and a 96-token output limit. Four paired rounds
alternate ordering, with eight seconds between requests. No outliers removed.
Time starts before each request, including session construction, appending
messages, selection, routing and generation on the LRE side. The reported
compaction_ms includes all session preparation. Calibration, countTokens for
both candidates, policy probes, pauses and report writing are outside timing.
The counter uses precomputed model-specific compact counts. No retry.

The router ranks both Flash-Lite profiles using estimated input and maximum
output. Only the selected 3.1 model generates. The 3.5 candidate is priced
and tokenized only. [Published standard rates](https://aistudio.google.com/docs/pricing)
are uncached text rates in USD per million tokens. Input and output
are priced at USD 0.25 and 1.50 for 3.1, 0.30 and 2.50 for 3.5. Estimated
amounts exclude billing adjustments, free quotas and discounts. No invoices
were read. The LRE per-call policy caps total tokens at 2048, output at 96,
cost at USD 0.001, calls and iterations at one and timeout at 40 seconds.
These caps do not govern the direct control.

Negative probes use a capture adapter with dispatch disabled. They verify
the rejection codes, zero attempted sends and six block metrics. Counters
are pre-populated for repetition, call and iteration tests. This covers
generation limits, not tool policies, provider outages or timeout injection.
A local tracer records span names and metrics, not an external export.

## Observed results

| Metric | Direct | LRE compact |
|---|---:|---:|
| Messages | 427 | 27 |
| Input tokens | 10000 | 535 |
| Output tokens | 8 | 8 |
| Median first text (ms) | 1244.15 | 965.50 |
| Median total (ms) | 1281.00 | 1056.10 |
| Total time range (ms) | 1231-1586 | 960-2094 |
| Estimated USD per generation | 0.00251200 | 0.00014575 |
| Exact answers | 4/4 | 4/4 |

LRE was slower on pair two. Four pairs are descriptive only. This is not
a guarantee of latency, general answer quality or billing savings.
Replay checks content selection, payload digests, usage arithmetic, ledger,
routing, metrics and exact answers. The file digest detects changes relative
to this published copy. It does not authenticate the provider or certify timing.
The script digest records the original local file bytes including line endings.
