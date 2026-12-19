import pytest

from lre.retrieval.dependencies import groups
from lre.retrieval.sufficiency import InsufficientContextError, assess


def test_question_cannot_prove_itself():
    texts = ["D17 em Londrina e D21 em Curitiba", "Qual cidade atende a rota Sul?"]
    with pytest.raises(InsufficientContextError):
        assess(texts, ["a", "b"], groups(texts, ["a", "b"]), (0,), 1, phrases=("rota sul",))
    with pytest.raises(InsufficientContextError):
        assess(texts, ["a", "b"], groups(texts, ["a", "b"]), (0,), 1, required_ids=("missing",))


def test_requires_both_sources():
    texts = ["rota Sul usa D17", "D17 fica em Londrina", "pergunta"]
    ids = ["a", "b", "c"]
    evidence = assess(texts, ids, groups(texts, ids), (0,), 2, phrases=("rota sul", "Londrina"))
    assert evidence == frozenset({0, 1})
    with pytest.raises(InsufficientContextError):
        assess(texts, ids, groups(texts, ids), (), 2)
