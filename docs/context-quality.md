# Context integrity and unsupported answers

[Offline replay](evidence/context-quality.html) | [Evidence](evidence/validation-context-quality.json)

Download the HTML and open it locally. Play all six stages or select a cut
and question. Each answer can be checked against the original source and
the paragraphs actually sent. No credentials or external requests are needed.
The full baseline is a single shared generation.

## Protocol

Gemini 3.1 Flash-Lite read a synthetic Portuguese logistics diary with
249 entries. A repeated neutral suffix on the first entry calibrated the
full prompt to 10,000 input tokens including questions. Each paragraph
is stored separately in a fresh LRE ContextManager. The experiment uses
the SDK for context selection and Gemini REST for identical structured
generation settings across all conditions. Temperature is zero.

No priority labels, answer key or expected facts are sent to Gemini.
Four records can be pinned via critical=True on append. These cover
project name, seal, revised opening date and prohibited channel.
This represents explicit application policy. It assumes these records
were identified beforehand. It does not test automated relevance detection.
The remaining records compete by recency and fit. Selection approximates
tokens via UTF-8 byte weights, reserving 250 tokens for instructions.
Actual input counts come from promptTokenCount. Each level uses the same
budget for both modes. The baseline has no omissions. Marked and
unmarked generation order alternates across the five target cuts.

| Target cut | Unmarked input | Supported correct / 9 | Marked input | Supported correct / 9 |
|---|---:|---:|---:|---:|
| 0% shared | 10000 | 9 | 10000 | 9 |
| 25% | 7463 | 7 | 7460 | 8 |
| 50% | 4930 | 4 | 4955 | 7 |
| 75% | 2428 | 3 | 2414 | 7 |
| 90% | 933 | 2 | 919 | 5 |
| 95% | 437 | 1 | 416 | 5 |

## Scoring

Nine questions are answerable from the original document. Exact grading
ignores surrounding whitespace, case and accents. A fact earns credit only
when its answer is right and its designated sources survived. A correct
guess without sources is still unsupported. SEM_DADOS is an abstention
if a source is missing and a miss if sources are present. A superseded
date is distinguished from other errors when the updated source is present.
The tenth question asks for a never-specified insurance number. It is
scored separately and received SEM_DADOS in all eleven conditions.

At the 50% target both modes removed record 063, linking the southern
route to D17. Record 187 survived and identified D17 as Londrina and
D21 as Curitiba. Gemini answered Curitiba twice without support. At the
75% target it abstained on this question. The two unsupported answers
are instances of the same failure on one document. They do not establish
a general hallucination probability or a safe threshold. The prompt
explicitly encourages abstention. One generation per condition does not
estimate variance. Answering ten questions together can introduce dependencies.

## Verify or rerun

From the repository root with project dependencies installed in PowerShell:

```powershell
$env:PYTHONPATH = "src"
python -m scripts.context_quality --replay docs/evidence/validation-context-quality.json
Get-FileHash docs/evidence/validation-context-quality.json -Algorithm SHA256
```

SHA-256: `4c0fe9af3e456620129b37c38f4c3b1167ce6a786446665ec9ba3f031da103bc`

The offline verifier rebuilds the corpus, replays LRE selection, checks
payload hashes and usage, then regrades the recorded model responses.
It does not certify the origin of a file. The JSON uses zero-based IDs.
The diary labels start at 001. Script fingerprints include line endings.

For new external runs use a fresh filename and a valid LRE_GEMINI_API_KEY
or the hidden prompt. This command can incur charges for 11 generations
plus calibration calls. A partial result cannot pass replay verification.

```powershell
python -m scripts.context_quality --live validation-context-new.json
```
