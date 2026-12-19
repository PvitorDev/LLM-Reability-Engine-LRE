from contextlib import aclosing

import pytest

from lre import (
    ContextBudgetExceededError,
    ContextManager,
    ContextPolicy,
    InsufficientContextError,
    ReliabilityEngine,
    RetentionPolicy,
    SQLiteContextStore,
)
from lre.core.models import (
    ExecutionStatus,
    GenerateRequest,
    GenerateResponse,
    GenerateStreamEvent,
    Message,
    MessageRole,
    Usage,
)
from lre.providers import ProviderAdapter


def msg(text):
    return Message(role=MessageRole.USER, content=text)


def fixture(store=None):
    m = ContextManager(len, store=store)
    m.create_session("t", "s")
    ids = [
        m.append("t", "s", msg(text))
        for text in (
            "Rota Sul usa D17",
            "D17 fica em Londrina e D21 em Curitiba",
            "Assunto antigo",
            "Reuniao encerrada",
        )
    ]
    return m, ids


def test_auto_adapts_and_preserves_store():
    m, ids = fixture()
    policy = ContextPolicy(initial_tokens=1, required_topics=("rota sul", "D17"))
    result = m.retrieve("t", "s", "Qual a cidade da rota Sul?", max_tokens=4, policy=policy)
    assert result.selected_message_ids == tuple(ids[:2])
    assert result.token_count == 3 and result.retrieval.expanded
    assert result.retrieval.quality.valid
    assert len(m.get_messages("t", "s")) == 4
    with pytest.raises(ContextBudgetExceededError):
        m.retrieve("t", "s", "rota sul", max_tokens=2, policy=policy)
    with pytest.raises(InsufficientContextError):
        m.retrieve("t", "s", "apolice", max_tokens=4)


def test_current_and_critical_are_protected():
    m, ids = fixture()
    key = m.append("t", "s", msg("Restricao"), critical=True)
    result = m.retrieve("t", "s", "antigo", max_tokens=3, policy=ContextPolicy(initial_tokens=1))
    assert result.selected_message_ids == (ids[2], key)
    with pytest.raises(ContextBudgetExceededError):
        m.retrieve("t", "s", "antigo", max_tokens=2)
    with pytest.raises(ContextBudgetExceededError):
        m.retrieve(
            "t",
            "s",
            "antigo",
            max_tokens=3,
            policy=ContextPolicy(initial_tokens=1, allow_expansion=False),
        )


def test_custom_scorer_and_links():
    m, ids = fixture()
    result = m.retrieve(
        "t",
        "s",
        "meeting",
        max_tokens=3,
        policy=ContextPolicy(scorer=lambda q, t: float("Reuniao" in t), links=((ids[2], ids[3]),)),
    )
    assert result.selected_message_ids == tuple(ids[2:])


def test_isolation_and_retention():
    m = ContextManager(len, retention_policy=RetentionPolicy(max_messages=2))
    for tenant in ("a", "b"):
        m.create_session(tenant, "s")
    key = m.append("a", "s", msg("secret"))
    m.append("b", "s", msg("normal"))
    m.append("a", "s", msg("normal"))
    for tenant in ("a", "b"):
        with pytest.raises(InsufficientContextError):
            m.retrieve(
                tenant, "s", "normal", max_tokens=5, policy=ContextPolicy(required_ids=(key,))
            )


class Recorder(ProviderAdapter):
    name = "test"

    def __init__(self):
        self.calls = []

    async def generate(self, request):
        self.calls.append(request)
        return GenerateResponse(
            provider=self.name,
            model="demo",
            content="Londrina",
            status=ExecutionStatus.COMPLETED,
            usage=Usage(input_tokens=3, output_tokens=1),
        )

    async def generate_stream(self, request):
        self.calls.append(request)
        yield GenerateStreamEvent(
            provider=self.name, model="demo", event_type="chunk", content="Londrina"
        )
        yield GenerateStreamEvent(
            provider=self.name,
            model="demo",
            event_type="completed",
            usage=Usage(input_tokens=3, output_tokens=1),
        )


@pytest.mark.parametrize("stream", [False, True])
async def test_engine_persists_full_turn_only_after_completion(tmp_path, stream):
    store = SQLiteContextStore(tmp_path / "context.db")
    m, ids = fixture(store)
    provider = Recorder()
    engine = ReliabilityEngine({"test": provider}, context_manager=m)
    opts = dict(
        tenant_id="t",
        session_id="s",
        context_max_tokens=3,
        context_policy=ContextPolicy(initial_tokens=1),
    )
    q = GenerateRequest(provider="test", messages=[msg("rota sul")])
    try:
        with pytest.raises(InsufficientContextError):
            await engine.generate(
                GenerateRequest(provider="test", messages=[msg("apolice")]), **opts
            )
        assert not provider.calls
        if stream:
            async with aclosing(engine.generate_stream(q, **opts)) as events:
                await anext(events)
            assert len(m.get_messages("t", "s")) == 4
            events = [event async for event in engine.generate_stream(q, **opts)]
            assert events[-1].event_type == "completed"
        else:
            await engine.generate(q, **opts)
        assert [m.content for m in provider.calls[-1].messages] == [
            "Rota Sul usa D17",
            "D17 fica em Londrina e D21 em Curitiba",
            "rota sul",
        ]
        restored = ContextManager(len, store=store)
        assert len(restored.get_messages("t", "s")) == 6
        assert ids[2] in restored.retrieve("t", "s", "antigo", max_tokens=2).selected_message_ids
    finally:
        await engine.aclose()


def test_incomplete_location_match_blocks_dispatch():
    m = ContextManager(len)
    m.create_session("t", "s")
    m.append("t", "s", msg("O depósito D17 fica em Londrina e o D21 em Curitiba"))
    with pytest.raises(InsufficientContextError):
        m.retrieve("t", "s", "Qual a cidade do depósito que atende a rota Sul?", max_tokens=10)


def test_adaptive_expansion_to_cover_distinct_terms():
    m = ContextManager(len)
    m.create_session("t", "s")
    for text in ("solar", "vento", "chuva", "neve"):
        m.append("t", "s", msg(text))
    result = m.retrieve(
        "t",
        "s",
        "solar vento chuva neve",
        max_tokens=5,
        policy=ContextPolicy(initial_tokens=2, min_query_coverage=1.0),
    )
    assert result.retrieval.query_coverage == 1.0
    assert result.token_count == 5


def test_replay_previous_evidence_without_marking_or_answer_leakage():
    import json
    from pathlib import Path

    from scripts.context_quality import questions

    path = Path(__file__).resolve().parents[2] / "docs/evidence/validation-context-quality.json"
    docs = json.loads(path.read_text(encoding="utf8"))["docs"]
    m = ContextManager(
        lambda ms: sum(len(message.content.split()) + 4 for message in ms), additive_tokens=True
    )
    m.create_session("t", "s")
    ids = [m.append("t", "s", msg(doc)) for doc in docs]
    for item in questions(len(docs)):
        if not item.sources:
            with pytest.raises(InsufficientContextError):
                m.retrieve("t", "s", item.text, max_tokens=180)
            continue
        result = m.retrieve(
            "t", "s", item.text, max_tokens=180, policy=ContextPolicy(initial_tokens=24)
        )
        assert {ids[i] for i in item.sources} <= set(result.selected_message_ids)
        assert result.token_count <= 180 and result.retrieval.quality.valid


def test_offline_audit(capsys):
    from scripts.retrieval_replay import replay

    assert replay() == (9, 1)
    output = capsys.readouterr().out
    assert "063,187" in output and "BLOCKED" in output


def test_overlapping_terms_do_not_cross_tenants():
    m, ids = fixture()
    m.create_session("other", "s")
    m.append("other", "s", msg("D17 em Curitiba"))
    result = m.retrieve("t", "s", "rota sul", max_tokens=3)
    assert result.selected_message_ids == tuple(ids[:2])
    assert all("Curitiba" not in x.content or "Londrina" in x.content for x in result.messages)
