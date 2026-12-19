import json

import httpx
import pytest
from scripts.benchmark import benchmark, history, recovery, summary
from scripts.validation import Target


def test_history():
    original, compact, _ = history(10)
    assert len(original) == 10
    assert original[0] == compact[0] and original[-1] == compact[-1]
    assert 2 < len(compact) < 10
    assert compact[1].role == "user"


def fixture_client(request):
    payload = json.loads(request.content)
    assert payload["think"] is False
    n = len(payload["messages"])
    event = {
        "model": "demo",
        "message": {"content": "LIME"},
        "done": True,
        "prompt_eval_count": n * 10,
        "eval_count": 2,
    }
    if payload["stream"]:
        return httpx.Response(200, text=json.dumps(event) + "\n")
    return httpx.Response(200, json=event)


async def test_benchmark_orders_and_metrics():
    calls = []

    def handle(request):
        calls.append(json.loads(request.content))
        return fixture_client(request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        rows = await benchmark(Target("ollama", "demo", url="http://localhost"), client, 2, 10)
    assert len(rows) == 6
    assert calls[2] == calls[3]
    assert all(r.recalled for r in rows)
    assert all(r.peak_kib > 0 and r.ms >= r.ttft_ms for r in rows)
    assert summary(rows)["input_saved_pct"] > 0
    assert rows[0].mode != rows[3].mode


async def test_recovery():
    async with httpx.AsyncClient(transport=httpx.MockTransport(fixture_client)) as client:
        assert await recovery(Target("ollama", "demo", url="http://localhost"), client) == (1, 2)


async def test_missing_usage_fails():
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, text='{"done":true}'))
    ) as client:
        with pytest.raises(ValueError):
            await benchmark(Target("ollama", "demo", url="http://localhost"), client, 1, 10)


def test_cli_reports_skips_without_requests(monkeypatch, capsys, tmp_path):
    from scripts.validate_providers import main

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LRE_OLLAMA_MODEL", "")
    report = tmp_path / "report.json"
    assert main(["--report", str(report)]) == 2
    assert "SKIPPED" in capsys.readouterr().out
    assert len(json.loads(report.read_text())["providers"]) == 5


def test_external_requires_opt_in():
    from scripts.validate_providers import main

    with pytest.raises(SystemExit):
        main(["--provider", "openai"])


async def test_each_prompt_warmed_before_measuring():
    sizes = []

    def handle(request):
        sizes.append(len(json.loads(request.content)["messages"]))
        return fixture_client(request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        await benchmark(Target("ollama", "demo", url="http://localhost"), client, 1, 10)
    assert sizes[:2] == [4, 10]


async def test_session_and_cancellation():
    from scripts.benchmark import session_check

    async with httpx.AsyncClient(transport=httpx.MockTransport(fixture_client)) as client:
        assert await session_check(Target("ollama", "demo", url="http://localhost"), client)
