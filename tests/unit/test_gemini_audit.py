import json

import httpx
import pytest
from scripts.gemini_audit import EXPECTED, MODELS, audit, history, verify


def test_history_does_not_leak_answer():
    messages = history(120, 0)
    assert EXPECTED not in str(messages)
    assert all(code not in messages[-1].content for code in EXPECTED.split("|"))


def mock(req):
    raw = json.loads(req.content)
    if req.url.path.endswith("countTokens"):
        return httpx.Response(
            200, json={"totalTokens": 10000 if len(raw["contents"]) > 40 else 432}
        )
    assert req.url.path.endswith(MODELS[0] + ":streamGenerateContent")
    assert req.headers["x-goog-api-key"] == "client-value"
    event = {
        "modelVersion": MODELS[0],
        "candidates": [{"content": {"parts": [{"text": EXPECTED}]}, "finishReason": "STOP"}],
        "usageMetadata": {
            "promptTokenCount": 10000 if len(raw["contents"]) > 40 else 432,
            "candidatesTokenCount": 12,
            "totalTokenCount": 12 + (10000 if len(raw["contents"]) > 40 else 432),
        },
    }
    return httpx.Response(200, text="data: " + json.dumps(event) + "\n\n")


async def test_audit(tmp_path):
    path = tmp_path / "run.json"
    async with httpx.AsyncClient(transport=httpx.MockTransport(mock)) as client:
        await audit(client, "client-value", path, 2, 0)
    assert "client-value" not in path.read_text()
    data = json.loads(path.read_text())
    verify(data)
    assert [r["mode"] for r in data["runs"]] == ["direct", "lre", "lre", "direct"]
    data["runs"][0]["inputs"] = 1
    with pytest.raises(ValueError):
        verify(data)


async def test_quota_does_not_pass(tmp_path):
    path = tmp_path / "run.json"
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(429))
    ) as client:
        with pytest.raises(httpx.HTTPStatusError):
            await audit(client, "client-value", path, 1, 0)
    assert not path.exists() or not json.loads(path.read_text())["complete"]
