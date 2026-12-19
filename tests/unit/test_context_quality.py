import json

import httpx
import pytest
from scripts.context_quality import (
    UNKNOWN,
    build,
    grade,
    plan,
    questions,
    run,
    select,
    verify,
    wire,
)


def test_same_text_metadata_only():
    docs = build(180, 12)
    assert select(docs, 0, False) == select(docs, 0, True) == list(range(len(docs)))
    for marked in (False, True):
        ids = select(docs, 95, marked)
        content = json.dumps(wire(docs, ids)).lower()
        assert "critical" not in content and "critica" not in content
        assert len(ids) < len(docs) // 5
        if marked:
            assert all(i in ids for q in questions(len(docs)) if q.pinned for i in q.sources)
        else:
            assert 1 not in ids
    assert len(plan()) == 11


def test_unsupported_and_abstentions():
    q = questions(180)[0]
    assert grade(q, [], UNKNOWN) == "abstain"
    assert grade(q, [], q.answer) == "unsupported"
    assert grade(q, list(q.sources), UNKNOWN) == "miss"
    assert grade(q, list(q.sources), q.answer) == "correct"
    assert grade(q, [], "invention") == "unsupported"
    missing = questions(180)[-1]
    assert grade(missing, [], UNKNOWN) == "correct"
    assert grade(missing, [], "invention") == "unsupported"


async def test_replay_and_tampering(tmp_path):
    path = tmp_path / "test.json"

    def respond(req):
        text = json.loads(req.content)["contents"][0]["parts"][0]["text"]
        n = text.count("Registro ")
        if req.url.path.endswith("countTokens"):
            return httpx.Response(200, json={"totalTokens": 10000})
        return httpx.Response(
            200,
            json={
                "modelVersion": "gemini-3.1-flash-lite",
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {"parts": [{"text": json.dumps([UNKNOWN] * 10)}]},
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": round(10000 * n / 180),
                    "candidatesTokenCount": 30,
                    "totalTokenCount": round(10000 * n / 180) + 30,
                },
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        await run(client, "client-value", path, 0)
    assert "client-value" not in path.read_text()
    data = json.loads(path.read_text())
    verify(data)
    data["rows"][1]["ids"].pop()
    with pytest.raises(ValueError):
        verify(data)


async def test_near_target_calibrates_without_stalling(tmp_path):
    calls = []

    def respond(req):
        if not req.url.path.endswith("countTokens"):
            return httpx.Response(429)
        text = json.loads(req.content)["contents"][0]["parts"][0]["text"]
        calls.append(text)
        return httpx.Response(200, json={"totalTokens": 9835 + text.count(" ok")})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        with pytest.raises(httpx.HTTPStatusError):
            await run(client, "client-value", tmp_path / "partial.json", 0)
    assert len(calls) == 2
